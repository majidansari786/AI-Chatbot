import hashlib
import io
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import dotenv
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from embedder import BASE_DIR

dotenv.load_dotenv(BASE_DIR / ".env")

URLS_FILE = BASE_DIR / "portal_urls.txt"
STATE_FILE = BASE_DIR / "portal_state.json"
CACHE_DIR = BASE_DIR / "portal_cache"
REPORT_FILE = BASE_DIR / "PORTAL_FETCH.md"
ALLOWED_DOMAIN = "manavrachna.edu.in"
USER_AGENT_PRODUCT = "MRIIRS-StudentResearchBot/1.0"
REQUEST_INTERVAL_SECONDS = 3
REQUEST_TIMEOUT_SECONDS = 20
MIN_TEXT_CHARACTERS = 200
PORTAL_FETCH_ENABLED = os.getenv("PORTAL_FETCH_ENABLED", "false").strip().lower() == "true"
PORTAL_CONTACT_EMAIL = os.getenv("PORTAL_CONTACT_EMAIL", "").strip()
try:
    PORTAL_REFRESH_INTERVAL_HOURS = int(
        os.getenv("PORTAL_REFRESH_INTERVAL_HOURS", "24")
    )
except ValueError as exc:
    raise ValueError("PORTAL_REFRESH_INTERVAL_HOURS must be an integer of at least 24.") from exc
if PORTAL_REFRESH_INTERVAL_HOURS < 24:
    raise ValueError("PORTAL_REFRESH_INTERVAL_HOURS must be at least 24.")
REFRESH_INTERVAL = timedelta(hours=PORTAL_REFRESH_INTERVAL_HOURS)

STUDENT_DATA_PATTERN = re.compile(
    r"\b(?:student\s+(?:name|email|phone|mobile|id|number|address|"
    r"date\s+of\s+birth|dob)|(?:roll|enrol?ment|registration)\s*"
    r"(?:no\.?|number|id)|(?:student|roll|enrol?ment).{0,80}"
    r"(?:email|phone|mobile|address|date\s+of\s+birth|dob)|"
    r"(?:email|phone|mobile|address|date\s+of\s+birth|dob).{0,80}"
    r"(?:student|roll|enrol?ment))\b",
    re.IGNORECASE | re.DOTALL,
)


def _now_utc():
    return datetime.now(timezone.utc)


def _isoformat(value):
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse_datetime(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _load_urls(path=URLS_FILE):
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if value and not value.startswith("#") and value not in urls:
            urls.append(value)
    return urls


def _allowed_host(url):
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").casefold()
    return (
        parsed.scheme in {"http", "https"}
        and (host == ALLOWED_DOMAIN or host.endswith(f".{ALLOWED_DOMAIN}"))
        and not parsed.username
        and not parsed.password
    )


def _blocked_by_configured_robots_rules(url):
    parsed = urlsplit(url)
    if parsed.path.casefold().endswith((".doc", ".shtml")):
        return True
    return "?" in url and not parsed.query.casefold().startswith("utm_")


def _user_agent():
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", PORTAL_CONTACT_EMAIL):
        raise RuntimeError(
            "Set PORTAL_CONTACT_EMAIL to a valid contact email in the local .env file."
        )
    return f"{USER_AGENT_PRODUCT} (contact: {PORTAL_CONTACT_EMAIL})"


def _empty_state():
    return {
        "last_sync_at": None,
        "last_request_at": None,
        "url_config_hash": None,
        "pages": {},
        "last_results": [],
        "reindex_pending": False,
    }


def _load_state():
    if not STATE_FILE.is_file():
        return _empty_state()
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read portal synchronization state: {exc}") from exc
    required = {"last_sync_at", "last_request_at", "url_config_hash", "pages", "last_results"}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("Portal synchronization state does not match the expected schema.")
    if not isinstance(state["pages"], dict) or not isinstance(state["last_results"], list):
        raise ValueError("Portal synchronization state contains invalid page records.")
    state.setdefault("reindex_pending", False)
    return state


def _save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = STATE_FILE.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(STATE_FILE)


def _request(url, state, get, sleep, clock, headers):
    now = clock()
    previous_request = state.get("last_request_at")
    if previous_request:
        wait_seconds = (
            _parse_datetime(previous_request)
            + timedelta(seconds=REQUEST_INTERVAL_SECONDS)
            - now.astimezone(timezone.utc)
        ).total_seconds()
        if wait_seconds > 0:
            sleep(wait_seconds)

    try:
        response = get(
            url,
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except requests.RequestException:
        state["last_request_at"] = _isoformat(clock())
        _save_state(state)
        raise

    state["last_request_at"] = _isoformat(clock())
    _save_state(state)
    return response


def _robots_allowed(url, state, get, sleep, clock, headers, cache):
    if _blocked_by_configured_robots_rules(url):
        return False, "Blocked by the configured robots.txt rules."

    parsed = urlsplit(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in cache:
        robots_url = f"{origin}/robots.txt"
        try:
            response = _request(robots_url, state, get, sleep, clock, headers)
        except requests.RequestException as exc:
            cache[origin] = (False, f"Could not fetch robots.txt: {exc}")
        else:
            if response.status_code == 404:
                cache[origin] = (True, "No robots.txt was found.")
            elif response.status_code != 200:
                cache[origin] = (
                    False,
                    f"robots.txt returned HTTP {response.status_code}.",
                )
            else:
                parser = RobotFileParser()
                parser.set_url(robots_url)
                parser.parse(response.text.splitlines())
                allowed = parser.can_fetch(headers["User-Agent"], url)
                cache[origin] = (
                    allowed,
                    "Allowed by robots.txt." if allowed else "Disallowed by robots.txt.",
                )
    return cache[origin]


def _extract_html(response):
    soup = BeautifulSoup(response.text, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    is_login = (
        bool(re.search(r"\b(?:log\s*in|sign\s*in|authentication)\b", title, re.I))
        or soup.find("input", attrs={"type": re.compile(r"^password$", re.I)}) is not None
    )
    for element in soup(["script", "style", "noscript", "svg"]):
        element.decompose()
    body = soup.body or soup
    text = re.sub(r"\s+", " ", body.get_text(" ", strip=True)).strip()
    return text, is_login


def _extract_pdf(response):
    reader = PdfReader(io.BytesIO(response.content))
    text = " ".join(page.extract_text() or "" for page in reader.pages)
    return re.sub(r"\s+", " ", text).strip()


def _contains_student_personal_data(text):
    return STUDENT_DATA_PATTERN.search(text) is not None


def _is_login_url(url):
    login_segments = {"login", "log-in", "signin", "sign-in", "auth", "sso"}
    return any(segment.casefold() in login_segments for segment in urlsplit(url).path.split("/"))


def _cache_path(url):
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"


def _save_page(url, text, content_hash, fetched_at):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "url": url,
        "text": text,
        "content_hash": content_hash,
        "fetched_at": fetched_at,
    }
    path = _cache_path(url)
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _remove_cached_page(url):
    path = _cache_path(url)
    if path.is_file():
        path.unlink()


def _write_report(rows, output_path=REPORT_FILE, note=None):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Portal Fetch Report",
        "",
        note or "Fetch results recorded by the portal connector.",
        "",
        "| URL | HTTP status | Extracted characters | Fetched at (UTC) | Flag / note |",
        "|---|---:|---:|---|---|",
    ]
    if rows:
        for row in rows:
            lines.append(
                "| {url} | {status} | {characters} | {fetched_at} | {note} |".format(
                    url=row["url"].replace("|", r"\|"),
                    status=row["status"],
                    characters=row["characters"],
                    fetched_at=row["fetched_at"] or "—",
                    note=row["note"].replace("|", r"\|"),
                )
            )
    else:
        lines.append("| — | — | — | — | No URLs configured. |")
    lines.extend([
        "",
        f"Pages with fewer than {MIN_TEXT_CHARACTERS} extracted characters are flagged.",
        "No pages were fetched by JavaScript rendering; pages yielding no text are reported as such.",
        "Student personal-data screening uses conservative text-pattern checks and cannot guarantee detection of every personal identifier.",
        "",
    ])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def sync_portal(
    *,
    urls_file=URLS_FILE,
    request_get=None,
    sleep=None,
    clock=None,
    rebuild_index=None,
    report_file=REPORT_FILE,
):
    """Fetch only configured public URLs; network access is disabled unless opted in."""
    get = request_get or requests.get
    wait = sleep or time.sleep
    now = clock or _now_utc
    state = _load_state()
    urls = _load_urls(urls_file)
    config_hash = hashlib.sha256("\n".join(urls).encode("utf-8")).hexdigest()
    if not PORTAL_FETCH_ENABLED:
        rows = [
            {
                "url": url,
                "status": "NOT REQUESTED",
                "characters": "—",
                "fetched_at": "",
                "note": "Fetching is disabled pending explicit permission.",
            }
            for url in urls
        ]
        _write_report(
            rows,
            report_file,
            "No website requests were made; portal fetching is disabled.",
        )
        return {"rows": rows, "changed": False, "skipped": "disabled"}

    if state["reindex_pending"]:
        if rebuild_index is None:
            from embedder import rebuild_portal_index

            rebuild_index = rebuild_portal_index
        rebuild_index()
        state["reindex_pending"] = False
        _save_state(state)
        return {
            "rows": state["last_results"],
            "changed": True,
            "skipped": "pending_reindex",
        }

    if (
        state["url_config_hash"] == config_hash
        and state["last_sync_at"]
        and now().astimezone(timezone.utc) - _parse_datetime(state["last_sync_at"])
        < REFRESH_INTERVAL
    ):
        _write_report(
            state["last_results"],
            report_file,
            "Refresh skipped: the last configured portal refresh was less than 24 hours ago.",
        )
        return {
            "rows": state["last_results"],
            "changed": False,
            "skipped": "refresh_interval",
        }

    headers = {"User-Agent": _user_agent()}
    rows = []
    changed = False
    robots_cache = {}
    configured_urls = set(urls)
    for url in urls:
        row = {
            "url": url,
            "status": "NOT REQUESTED",
            "characters": "—",
            "fetched_at": "",
            "note": "",
        }
        rows.append(row)
        if not _allowed_host(url):
            row["note"] = "Rejected: URL must be an HTTP(S) URL on manavrachna.edu.in."
            continue
        if _is_login_url(url):
            row["note"] = "Skipped login page URL without requesting it."
            continue

        allowed, robots_note = _robots_allowed(
            url, state, get, wait, now, headers, robots_cache
        )
        if not allowed:
            row["note"] = robots_note
            continue

        try:
            response = _request(url, state, get, wait, now, headers)
        except requests.RequestException as exc:
            row["fetched_at"] = _isoformat(now())
            row["status"] = "REQUEST ERROR"
            row["note"] = f"{type(exc).__name__}; cached content retained if available."
            continue

        fetched_at = _isoformat(now())
        row["fetched_at"] = fetched_at
        row["status"] = str(response.status_code)
        if response.status_code != 200:
            row["note"] = "Non-200 response; cached content retained if available."
            continue

        content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        path = urlsplit(url).path.casefold()
        try:
            if content_type == "application/pdf" or path.endswith(".pdf"):
                text = _extract_pdf(response)
            elif content_type in {"text/html", "application/xhtml+xml"}:
                text, is_login_page = _extract_html(response)
                if is_login_page:
                    _remove_cached_page(url)
                    changed = state["pages"].pop(url, None) is not None or changed
                    row["note"] = "Skipped login page; cached page removed."
                    continue
            else:
                row["note"] = f"Skipped unsupported content type: {content_type or 'unknown'}."
                continue
        except (PdfReadError, ValueError, requests.RequestException) as exc:
            row["note"] = f"Could not extract page text: {type(exc).__name__}."
            continue

        row["characters"] = len(text)
        if not text:
            row["note"] = "No text extracted; possibly JavaScript-rendered. No text was guessed."
            _remove_cached_page(url)
            changed = state["pages"].pop(url, None) is not None or changed
            continue
        if _contains_student_personal_data(text):
            row["note"] = "Skipped possible student personal data; cached page removed."
            _remove_cached_page(url)
            changed = state["pages"].pop(url, None) is not None or changed
            continue

        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        previous_page = state["pages"].get(url)
        if previous_page is None or previous_page.get("content_hash") != content_hash:
            changed = True
            _save_page(url, text, content_hash, fetched_at)
        else:
            cached_path = _cache_path(url)
            if not cached_path.is_file():
                changed = True
                _save_page(url, text, content_hash, fetched_at)
            else:
                cached_page = json.loads(cached_path.read_text(encoding="utf-8"))
                cached_page["fetched_at"] = fetched_at
                temporary_path = cached_path.with_suffix(".tmp")
                temporary_path.write_text(
                    json.dumps(cached_page, ensure_ascii=False),
                    encoding="utf-8",
                )
                temporary_path.replace(cached_path)
        state["pages"][url] = {
            "content_hash": content_hash,
            "fetched_at": fetched_at,
            "characters": len(text),
        }
        if len(text) < MIN_TEXT_CHARACTERS:
            row["note"] = f"Very little extracted text (under {MIN_TEXT_CHARACTERS} characters)."
        else:
            row["note"] = robots_note

    for old_url in set(state["pages"]) - configured_urls:
        _remove_cached_page(old_url)
        state["pages"].pop(old_url, None)
        changed = True

    state["url_config_hash"] = config_hash
    state["last_sync_at"] = _isoformat(now())
    state["last_results"] = rows
    state["reindex_pending"] = changed
    _save_state(state)
    if changed:
        if rebuild_index is None:
            from embedder import rebuild_portal_index

            rebuild_index = rebuild_portal_index
        rebuild_index()
        state["reindex_pending"] = False
        _save_state(state)

    _write_report(rows, report_file)
    return {"rows": rows, "changed": changed, "skipped": None}


if __name__ == "__main__":
    result = sync_portal()
    print(f"Portal sync skipped: {result['skipped']}" if result["skipped"] else "Portal sync complete.")
