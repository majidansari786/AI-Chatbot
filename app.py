import hashlib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import bcrypt
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from openai import APIError

import prompt
from embedder import BASE_DIR
from prompt import handle_user_query, rebuild_knowledge_base

# ---------------------------------------------------------------------------
# Session-based authentication & RBAC
# ---------------------------------------------------------------------------


def _load_auth_config():
    """Load bcrypt-hashed credentials from st.secrets (deployment) or .env (local).

    Returns (credentials, admin_users) where credentials maps username -> bcrypt
    hash and admin_users is the set of usernames with the admin role.
    GROQ_API_KEY is deliberately not touched here; it stays in its own secret.
    """
    credentials = {}
    admin_users = {"admin"}

    # st.secrets takes precedence in deployed Streamlit environments.
    try:
        if "credentials" in st.secrets:
            for username in st.secrets["credentials"]:
                credentials[str(username)] = str(st.secrets["credentials"][username])
    except Exception:
        pass
    try:
        raw_admins = st.secrets.get("admin_users", None)
        if raw_admins:
            admin_users = {str(u) for u in raw_admins}
    except Exception:
        pass

    # .env / environment variables for local development.
    for env_var, username in (
        ("ADMIN_PASSWORD_HASH", "admin"),
        ("USER_PASSWORD_HASH", "user"),
    ):
        value = os.getenv(env_var)
        if value:
            credentials[username] = value

    raw_admin_users = os.getenv("ADMIN_USERS")
    if raw_admin_users:
        admin_users = {u.strip() for u in raw_admin_users.split(",") if u.strip()}

    return credentials, admin_users


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def is_admin() -> bool:
    """True when the current session is authenticated as an admin."""
    return (
        st.session_state.get("authenticated")
        and st.session_state.get("user_role") == "admin"
    )


def require_role(role: str) -> None:
    """Gate the current run to the given role; show an error and stop otherwise."""
    if not st.session_state.get("authenticated"):
        st.error("Please log in to continue.")
        st.stop()
    if st.session_state.get("user_role") != role:
        st.error(f"This action requires the {role} role.")
        st.stop()


_LOGIN_ATTEMPT_LIMIT = 5
_LOCKOUT_MINUTES = 15


def _is_login_locked() -> bool:
    locked_until = st.session_state.get("login_locked_until")
    if locked_until is None:
        return False
    return datetime.now() < locked_until


def _record_failed_login() -> None:
    attempts = st.session_state.get("login_attempts", 0) + 1
    st.session_state.login_attempts = attempts
    if attempts >= _LOGIN_ATTEMPT_LIMIT:
        st.session_state.login_locked_until = datetime.now() + timedelta(
            minutes=_LOCKOUT_MINUTES
        )


def _render_login_form() -> None:
    st.title("🔐 Xavier AI — Sign in")
    credentials, admin_users = _load_auth_config()
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if _is_login_locked():
        locked_until = st.session_state.get("login_locked_until")
        remaining = int((locked_until - datetime.now()).total_seconds() // 60) + 1
        st.error(
            f"Too many failed login attempts. Try again in {remaining} minute(s)."
        )
        st.stop()

    if st.button("Sign in", use_container_width=True):
        stored_hash = credentials.get(username)
        if stored_hash and _verify_password(password, stored_hash):
            st.session_state.authenticated = True
            st.session_state.auth_timestamp = datetime.now()
            st.session_state.username = username
            st.session_state.user_role = (
                "admin" if username in admin_users else "user"
            )
            st.session_state.login_attempts = 0
            st.session_state.login_locked_until = None
            st.rerun()
        else:
            _record_failed_login()
            attempts_left = _LOGIN_ATTEMPT_LIMIT - st.session_state.login_attempts
            st.error(
                f"Invalid username or password. {attempts_left} attempt(s) remaining."
            )
    st.caption(
        "Configure credentials in st.secrets ([credentials] table) or via "
        "ADMIN_PASSWORD_HASH / USER_PASSWORD_HASH in .env."
    )


st.set_page_config(
    page_title="Xavier AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Auth session-state defaults.
SESSION_TIMEOUT_MINUTES = 30

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "user_role" not in st.session_state:
    st.session_state.user_role = None
if "username" not in st.session_state:
    st.session_state.username = None
if "auth_timestamp" not in st.session_state:
    st.session_state.auth_timestamp = None

# Session timeout: expire authenticated sessions after SESSION_TIMEOUT_MINUTES.
if st.session_state.get("authenticated"):
    auth_timestamp = st.session_state.get("auth_timestamp")
    if auth_timestamp is None:
        # Defensive: authenticated but no timestamp — force re-login.
        st.session_state.authenticated = False
        st.session_state.username = None
        st.session_state.user_role = None
    elif datetime.now() - auth_timestamp > timedelta(minutes=SESSION_TIMEOUT_MINUTES):
        st.session_state.authenticated = False
        st.session_state.username = None
        st.session_state.user_role = None
        st.session_state.auth_timestamp = None
        st.info("Your session has expired. Please sign in again.")

# Login gate: nothing below this runs until the user signs in.
if not st.session_state.get("authenticated"):
    _render_login_form()
    st.stop()

WELCOME_MESSAGE = "Hello! I can answer questions using the documents you upload."


def chat_history_file_for(username=None):
    """Return the chat history file for the given authenticated user.

    Each user gets their own file (chat_history_<username>.json) so users only
    ever see their own chats. Falls back to the shared chat_history.json when no
    username is available.
    """
    if username:
        return BASE_DIR / f"chat_history_{username}.json"
    return BASE_DIR / "chat_history.json"


def create_chat():
    return {
        "title": "New chat",
        "messages": [AIMessage(content=WELCOME_MESSAGE)],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def load_chats():
    username = st.session_state.get("username")
    history_file = chat_history_file_for(username)
    if not history_file.is_file():
        return {}
    try:
        saved = json.loads(history_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(f"Could not read saved chat history: {exc}")
        return {}

    chats = {}
    for chat_id, value in saved.items():
        messages = []
        for item in value.get("messages", []):
            content = item.get("content", "")
            if item.get("role") == "user":
                messages.append(HumanMessage(content=content))
            elif item.get("role") == "assistant":
                messages.append(AIMessage(content=content))
        chats[chat_id] = {
            "title": value.get("title", "New chat"),
            "messages": messages or [AIMessage(content=WELCOME_MESSAGE)],
            "created_at": value.get("created_at", datetime.now().isoformat()),
        }
    return chats


def save_chats():
    payload = {
        chat_id: {
            "title": chat["title"],
            "created_at": chat["created_at"],
            "messages": [
                {
                    "role": "user" if isinstance(message, HumanMessage) else "assistant",
                    "content": message.content,
                }
                for message in chat["messages"]
            ],
        }
        for chat_id, chat in st.session_state.chats.items()
    }
    username = st.session_state.get("username")
    history_file = chat_history_file_for(username)
    temporary_path = history_file.with_suffix(".tmp")
    try:
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(history_file)
    except OSError as exc:
        st.error(f"Could not save chat history: {exc}")


def has_user_message(chat):
    return any(isinstance(message, HumanMessage) for message in chat["messages"])


def render_follow_up_buttons(chat_id, message_index, questions):
    """Render clickable suggested follow-up questions below an assistant answer.

    Clicking a button stores the question in session state and reruns the app so
    it is submitted exactly like a message typed into the chat input.
    """
    if not questions:
        return
    st.markdown("**Suggested follow-up questions:**")
    columns = st.columns(len(questions))
    for position, question in enumerate(questions):
        if columns[position].button(
            question,
            key=f"followup_{chat_id}_{message_index}_{position}",
            use_container_width=True,
        ):
            st.session_state.pending_follow_up = question
            st.rerun()


if "chats" not in st.session_state:
    st.session_state.chats = load_chats()
    if not st.session_state.chats:
        initial_id = str(uuid4())
        st.session_state.chats[initial_id] = create_chat()
    st.session_state.current_chat_id = next(iter(st.session_state.chats))

if st.session_state.current_chat_id not in st.session_state.chats:
    st.session_state.current_chat_id = next(iter(st.session_state.chats))
current_chat = st.session_state.chats[st.session_state.current_chat_id]
current_chat_id = st.session_state.current_chat_id

if "follow_ups" not in st.session_state:
    st.session_state.follow_ups = {}
if "pending_follow_up" not in st.session_state:
    st.session_state.pending_follow_up = None

prompt.initialize_knowledge_graph()
if prompt.graph_update_error:
    st.warning(f"Knowledge graph update issues: {prompt.graph_update_error}")
if prompt.index_update_error:
    st.warning(f"Document index update issues: {prompt.index_update_error}")

st.sidebar.title("Xavier")
if st.sidebar.button("🚪 Logout", use_container_width=True):
    for key in (
        "authenticated",
        "user_role",
        "username",
        "auth_timestamp",
        "login_attempts",
        "login_locked_until",
    ):
        st.session_state.pop(key, None)
    st.rerun()

if is_admin():
    if st.sidebar.button("＋ New chat", use_container_width=True):
        require_role("admin")
        if has_user_message(current_chat):
            new_id = str(uuid4())
            st.session_state.chats[new_id] = create_chat()
            st.session_state.current_chat_id = new_id
            save_chats()
        st.rerun()
else:
    st.sidebar.caption("＋ New chat is admin-only.")

st.sidebar.subheader("Chat history")
for chat_id, chat in sorted(
    st.session_state.chats.items(),
    key=lambda item: item[1]["created_at"],
    reverse=True,
):
    title = chat["title"]
    if chat_id == st.session_state.current_chat_id:
        title = f"• {title}"
    if st.sidebar.button(title, key=f"history_{chat_id}", use_container_width=True):
        st.session_state.current_chat_id = chat_id
        st.rerun()

st.sidebar.divider()
uploaded_files = []
image_upload = None
if is_admin():
    st.sidebar.subheader("Add documents")
    uploaded_files = [
        ("pdf", st.sidebar.file_uploader("PDF", type=["pdf"]), "pdf"),
        ("docx", st.sidebar.file_uploader("DOCX", type=["docx"]), "docx"),
        ("excel", st.sidebar.file_uploader("Excel", type=["xlsx", "xls"]), "excel"),
    ]
    image_upload = st.sidebar.file_uploader(
        "Image (not indexed yet)",
        type=["png", "jpg", "jpeg"],
    )
else:
    st.sidebar.caption("Document upload and index rebuild are admin-only.")

st.sidebar.divider()
with st.sidebar.expander("🕸️ Knowledge Graph", expanded=False):
    kg = getattr(prompt, "knowledge_graph", None)
    if kg is None or kg.number_of_nodes() == 0:
        st.caption("No knowledge graph data available.")
    else:
        try:
            nodes = [
                {"entity": node_id, "name": attributes.get("name", node_id)}
                for node_id, attributes in sorted(kg.nodes(data=True))
            ]
            relationships = [
                {
                    "source": source,
                    "relation": attributes.get("relation", ""),
                    "target": target,
                    "source_file": attributes.get("source_file", ""),
                    "chunk_id": attributes.get("chunk_id", ""),
                }
                for source, target, key, attributes in sorted(
                    kg.edges(keys=True, data=True),
                    key=lambda edge: (edge[0], edge[1], edge[2]),
                )
            ]
            st.write(
                f"{kg.number_of_nodes()} entities · {kg.number_of_edges()} relationships"
            )
            st.write("**Entities**")
            st.write(nodes)
            st.write("**Relationships**")
            st.write(relationships)
        except Exception as exc:  # pragma: no cover - visualization is best-effort
            st.caption(f"Could not render knowledge graph: {exc}")

st.title("🤖 Xavier AI — Chat with Documents")

with st.container():
    for index, message in enumerate(current_chat["messages"]):
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        avatar = "🧑" if role == "user" else "🤖"
        with st.chat_message(role, avatar=avatar):
            st.markdown(message.content)
            if role == "assistant":
                follow_up_questions = (
                    st.session_state.follow_ups.get(current_chat_id, {}).get(index, [])
                )
                render_follow_up_buttons(
                    current_chat_id, index, follow_up_questions
                )

for file_type, uploaded_file, folder_name in uploaded_files:
    if uploaded_file is None:
        continue

    content = uploaded_file.getvalue()
    signature = hashlib.sha256(
        f"{file_type}:{uploaded_file.name}:".encode("utf-8") + content
    ).hexdigest()
    session_key = f"indexed_{file_type}"
    if st.session_state.get(session_key) == signature:
        continue

    safe_name = Path(uploaded_file.name).name
    destination_dir = BASE_DIR / folder_name
    destination = destination_dir / safe_name

    with st.status(f"Processing {safe_name}...", expanded=True) as status:
        try:
            destination_dir.mkdir(parents=True, exist_ok=True)
            st.write("Saving uploaded file...")
            destination.write_bytes(content)
            st.write("Reading document and building the FAISS index...")
            rebuild_knowledge_base()
        except (APIError, OSError, ValueError, RuntimeError) as exc:
            error_message = prompt.safe_error_message(exc)
            print(
                f"[File sync] file={folder_name}/{safe_name} chunks=0 "
                f"vectors=0 triples=0 errors=upload: {error_message}"
            )
            status.update(label=f"Could not index {safe_name}", state="error")
            st.error(f"Document indexing failed: {error_message}")
        else:
            st.session_state[session_key] = signature
            report = prompt.last_file_update_report.get(
                f"{folder_name}/{safe_name}"
            )
            if report is None:
                status.update(label=f"{safe_name} was not indexed", state="error")
                st.error(f"No indexing report was produced for {safe_name}.")
            elif report["errors"]:
                status.update(label=f"{safe_name} processed with errors", state="error")
                st.error(
                    f"{safe_name}: {report['chunks']} chunks, "
                    f"{report['vectors']} vectors, {report['triples']} triples. "
                    + "; ".join(report["errors"])
                )
            else:
                status.update(label=f"{safe_name} is ready", state="complete")
                st.success(
                    f"Indexed {safe_name}: {report['chunks']} chunks, "
                    f"{report['vectors']} vectors, {report['triples']} triples."
                )

if image_upload is not None:
    st.info("Image uploads are not currently indexed. Upload PDF, DOCX, or Excel documents.")

if is_admin():
    with st.sidebar.expander("Evaluation"):
        st.caption("The built-in benchmark expects the original two PDF filenames. Edit evaluation.py for your corpus.")
        if st.button("Run evaluation", disabled=prompt.qa_chain is None):
            require_role("admin")
            from evaluation import run_benchmark

            try:
                with st.spinner("Running live evaluation questions..."):
                    rows, fallback_rows, summary = run_benchmark()
                st.session_state.evaluation = (rows, fallback_rows, summary)
            except (APIError, OSError, RuntimeError, ValueError) as exc:
                st.error(f"Evaluation failed: {exc}")
else:
    st.sidebar.caption("Evaluation is admin-only.")

if "evaluation" in st.session_state:
    rows, fallback_rows, summary = st.session_state.evaluation
    st.subheader("Evaluation results")
    metrics = st.columns(4)
    metrics[0].metric("Accuracy", f"{summary['accuracy']:.0%}")
    metrics[1].metric("Precision@4", f"{summary['precision_at_4']:.0%}")
    metrics[2].metric("Median", f"{summary['median_latency']:.2f}s")
    metrics[3].metric("P95", f"{summary['p95_latency']:.2f}s")
    st.caption(
        f"Recall@4: {summary['recall_at_4']:.0%} · "
        f"Groundedness: {summary['groundedness']:.0%} · "
        f"Fallback quality: {summary['fallback_quality']:.0%} · "
        f"Portal freshness: {summary['portal_freshness']}"
    )
    st.dataframe(rows, use_container_width=True)
    st.dataframe(fallback_rows, use_container_width=True)

pending_follow_up = st.session_state.pop("pending_follow_up", None)
user_input = st.chat_input("Ask about your documents...")
effective_input = pending_follow_up or user_input

if effective_input:
    # Clear stale suggestions from a previous turn before processing this input.
    st.session_state.follow_up_questions = []
    current_chat["messages"].append(HumanMessage(content=effective_input))

    if current_chat["title"] == "New chat":
        current_chat["title"] = effective_input[:40] + (
            "..." if len(effective_input) > 40 else ""
        )
    save_chats()

    with st.chat_message("user", avatar="🧑"):
        st.markdown(effective_input)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching your documents and generating an answer..."):
            try:
                result = handle_user_query(
                    effective_input, current_chat["messages"][:-1]
                )
            except (APIError, OSError, RuntimeError, ValueError) as exc:
                error_message = prompt.safe_error_message(exc)
                st.error(f"Request failed: {error_message}")
                answer = f"Request failed: {error_message}"
                sources = []
                route = "error"
            else:
                answer = result["answer"]
                sources = result["sources"]
                route = result["route"]
                st.markdown(answer)
                follow_up_questions = prompt.generate_follow_up_questions(
                    answer,
                    context=" | ".join(sources) if sources else "",
                )
                assistant_index = len(current_chat["messages"])
                st.session_state.follow_ups.setdefault(current_chat_id, {})[
                    assistant_index
                ] = follow_up_questions
                render_follow_up_buttons(
                    current_chat_id, assistant_index, follow_up_questions
                )
            st.caption(f"Route: {route}")
            with st.expander("📚 Sources"):
                if sources:
                    for source in sources:
                        st.markdown(f"- `{source}`")
                else:
                    st.caption("No sources retrieved.")

    answer += "\n\n**Sources:**\n" + (
        "\n".join(f"- `{source}`" for source in sources) if sources else "- None"
    )
    current_chat["messages"].append(AIMessage(content=answer))
    save_chats()


