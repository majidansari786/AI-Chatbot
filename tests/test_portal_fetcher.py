import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import embedder
import portal_fetcher


NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
PORTAL_URL = "https://www.manavrachna.edu.in/about"


def _response(status, *, text="", content=b"", content_type="text/html"):
    return SimpleNamespace(
        status_code=status,
        text=text,
        content=content,
        headers={"Content-Type": content_type},
    )


def _configure_portal(tmp_path, monkeypatch, urls):
    urls_file = tmp_path / "portal_urls.txt"
    urls_file.write_text("\n".join(urls), encoding="utf-8")
    monkeypatch.setattr(portal_fetcher, "STATE_FILE", tmp_path / "portal_state.json")
    monkeypatch.setattr(portal_fetcher, "CACHE_DIR", tmp_path / "portal_cache")
    monkeypatch.setattr(portal_fetcher, "PORTAL_FETCH_ENABLED", True)
    monkeypatch.setattr(portal_fetcher, "PORTAL_CONTACT_EMAIL", "research@example.edu")
    return urls_file


def test_custom_robots_wildcard_rules():
    assert portal_fetcher._blocked_by_configured_robots_rules(
        "https://www.manavrachna.edu.in/files/notice.doc"
    )
    assert portal_fetcher._blocked_by_configured_robots_rules(
        "https://www.manavrachna.edu.in/page.shtml"
    )
    assert portal_fetcher._blocked_by_configured_robots_rules(
        "https://www.manavrachna.edu.in/page?view=full"
    )
    assert not portal_fetcher._blocked_by_configured_robots_rules(
        "https://www.manavrachna.edu.in/page?utm_source=research"
    )


def test_disabled_fetch_makes_no_http_request(tmp_path, monkeypatch):
    urls_file = _configure_portal(tmp_path, monkeypatch, [PORTAL_URL])
    monkeypatch.setattr(portal_fetcher, "PORTAL_FETCH_ENABLED", False)
    request_get = Mock()
    report_file = tmp_path / "PORTAL_FETCH.md"

    result = portal_fetcher.sync_portal(
        urls_file=urls_file,
        request_get=request_get,
        report_file=report_file,
    )

    request_get.assert_not_called()
    assert result["skipped"] == "disabled"
    assert "No website requests were made" in report_file.read_text(encoding="utf-8")
    assert result["rows"][0]["status"] == "NOT REQUESTED"


def test_missing_contact_and_unlisted_domain_never_make_requests(
    tmp_path, monkeypatch
):
    urls_file = _configure_portal(
        tmp_path, monkeypatch, ["https://example.org/not-allowed"]
    )
    request_get = Mock()
    monkeypatch.setattr(portal_fetcher, "PORTAL_CONTACT_EMAIL", "")

    with pytest.raises(RuntimeError, match="PORTAL_CONTACT_EMAIL"):
        portal_fetcher.sync_portal(
            urls_file=urls_file,
            request_get=request_get,
            report_file=tmp_path / "PORTAL_FETCH.md",
        )
    request_get.assert_not_called()

    monkeypatch.setattr(portal_fetcher, "PORTAL_CONTACT_EMAIL", "research@example.edu")
    result = portal_fetcher.sync_portal(
        urls_file=urls_file,
        request_get=request_get,
        clock=lambda: NOW,
        report_file=tmp_path / "PORTAL_FETCH.md",
    )
    request_get.assert_not_called()
    assert "Rejected" in result["rows"][0]["note"]


def test_fetches_only_listed_page_after_robots_check_and_reindexes_change(
    tmp_path, monkeypatch
):
    urls_file = _configure_portal(tmp_path, monkeypatch, [PORTAL_URL])
    long_text = "Public university information. " * 12
    request_get = Mock(side_effect=[
        _response(200, text="User-agent: *\nAllow: /"),
        _response(
            200,
            text=f'<html><body>{long_text}<a href="https://external.example/"></a></body></html>',
        ),
    ])
    sleep = Mock()
    rebuild_index = Mock()
    report_file = tmp_path / "PORTAL_FETCH.md"

    result = portal_fetcher.sync_portal(
        urls_file=urls_file,
        request_get=request_get,
        sleep=sleep,
        clock=lambda: NOW,
        rebuild_index=rebuild_index,
        report_file=report_file,
    )

    assert result["changed"] is True
    assert result["rows"][0]["status"] == "200"
    assert result["rows"][0]["characters"] == len(long_text.strip())
    assert request_get.call_count == 2
    assert request_get.call_args_list[0].args[0] == (
        "https://www.manavrachna.edu.in/robots.txt"
    )
    assert request_get.call_args_list[1].args[0] == PORTAL_URL
    assert request_get.call_args_list[1].kwargs["allow_redirects"] is False
    assert request_get.call_args_list[1].kwargs["headers"]["User-Agent"] == (
        "MRIIRS-StudentResearchBot/1.0 (contact: research@example.edu)"
    )
    sleep.assert_called_once_with(3)
    rebuild_index.assert_called_once_with()
    report = report_file.read_text(encoding="utf-8")
    assert PORTAL_URL in report
    assert "Public university information" not in report

    second_get = Mock()
    second_result = portal_fetcher.sync_portal(
        urls_file=urls_file,
        request_get=second_get,
        clock=lambda: NOW,
        report_file=report_file,
    )
    second_get.assert_not_called()
    assert second_result["skipped"] == "refresh_interval"


def test_custom_block_and_robots_disallow_prevent_page_request(
    tmp_path, monkeypatch
):
    urls_file = _configure_portal(
        tmp_path,
        monkeypatch,
        [
            "https://www.manavrachna.edu.in/private?view=full",
            "https://www.manavrachna.edu.in/private",
        ],
    )
    request_get = Mock(return_value=_response(
        200, text="User-agent: *\nDisallow: /private"
    ))

    result = portal_fetcher.sync_portal(
        urls_file=urls_file,
        request_get=request_get,
        sleep=Mock(),
        clock=lambda: NOW,
        rebuild_index=Mock(),
        report_file=tmp_path / "PORTAL_FETCH.md",
    )

    assert request_get.call_count == 1
    assert result["rows"][0]["status"] == "NOT REQUESTED"
    assert "configured robots.txt rules" in result["rows"][0]["note"]
    assert result["rows"][1]["status"] == "NOT REQUESTED"
    assert "Disallowed by robots.txt" in result["rows"][1]["note"]


def test_login_personal_data_and_no_text_are_skipped(tmp_path, monkeypatch):
    login_url = "https://www.manavrachna.edu.in/login"
    personal_url = "https://www.manavrachna.edu.in/students"
    js_url = "https://www.manavrachna.edu.in/dynamic"
    urls_file = _configure_portal(
        tmp_path, monkeypatch, [login_url, personal_url, js_url]
    )
    request_get = Mock(side_effect=[
        _response(200, text="User-agent: *\nAllow: /"),
        _response(
            200,
            text="<html><body>Student Name: Example Student; Student Email: student@example.edu</body></html>",
        ),
        _response(
            200,
            text="<html><body><script>renderPage()</script></body></html>",
        ),
    ])
    rebuild_index = Mock()

    result = portal_fetcher.sync_portal(
        urls_file=urls_file,
        request_get=request_get,
        sleep=Mock(),
        clock=lambda: NOW,
        rebuild_index=rebuild_index,
        report_file=tmp_path / "PORTAL_FETCH.md",
    )

    assert request_get.call_count == 3
    assert result["rows"][0]["status"] == "NOT REQUESTED"
    assert "Skipped login page URL" in result["rows"][0]["note"]
    assert "possible student personal data" in result["rows"][1]["note"]
    assert "possibly JavaScript-rendered" in result["rows"][2]["note"]
    assert list((tmp_path / "portal_cache").glob("*.json")) == []
    rebuild_index.assert_not_called()


def test_pdf_content_is_extracted_from_mocked_response(tmp_path, monkeypatch):
    url = "https://www.manavrachna.edu.in/public-report.pdf"
    urls_file = _configure_portal(tmp_path, monkeypatch, [url])
    extracted_text = "Public annual report. " * 12
    fake_reader = Mock(return_value=SimpleNamespace(
        pages=[SimpleNamespace(extract_text=lambda: extracted_text)]
    ))
    monkeypatch.setattr(portal_fetcher, "PdfReader", fake_reader)
    request_get = Mock(side_effect=[
        _response(200, text="User-agent: *\nAllow: /"),
        _response(200, content=b"mocked PDF bytes", content_type="application/pdf"),
    ])

    result = portal_fetcher.sync_portal(
        urls_file=urls_file,
        request_get=request_get,
        sleep=Mock(),
        clock=lambda: NOW,
        rebuild_index=Mock(),
        report_file=tmp_path / "PORTAL_FETCH.md",
    )

    assert result["rows"][0]["characters"] == len(extracted_text.strip())
    assert fake_reader.call_args.args[0].read() == b"mocked PDF bytes"


def test_portal_cache_is_separate_from_document_index(tmp_path, monkeypatch):
    cache_dir = tmp_path / "portal_cache"
    cache_dir.mkdir()
    (cache_dir / "page.json").write_text(json.dumps({
        "url": PORTAL_URL,
        "text": "Cached public page text",
        "fetched_at": "2026-12-21T12:00:00+00:00",
    }), encoding="utf-8")
    monkeypatch.setattr(embedder, "PDF_DIR", tmp_path / "pdf")
    monkeypatch.setattr(embedder, "DOCX_DIR", tmp_path / "docx")
    monkeypatch.setattr(embedder, "EXCEL_DIR", tmp_path / "excel")
    monkeypatch.setattr(embedder, "PORTAL_CACHE_DIR", cache_dir)

    documents = embedder._load_portal_documents()

    portal_document = next(document for document in documents if document.metadata.get("source_type") == "portal")
    assert portal_document.page_content == "Cached public page text"
    assert portal_document.metadata["source"] == PORTAL_URL
    assert embedder._load_documents() == []
