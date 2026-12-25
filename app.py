import hashlib
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from openai import APIError

import prompt
from embedder import BASE_DIR
from prompt import handle_user_query, rebuild_knowledge_base

st.set_page_config(
    page_title="Xavier AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHAT_HISTORY_FILE = BASE_DIR / "chat_history.json"
WELCOME_MESSAGE = "Hello! I can answer questions using the documents you upload."


def create_chat():
    return {
        "title": "New chat",
        "messages": [AIMessage(content=WELCOME_MESSAGE)],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def load_chats():
    if not CHAT_HISTORY_FILE.is_file():
        return {}
    try:
        saved = json.loads(CHAT_HISTORY_FILE.read_text(encoding="utf-8"))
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
    temporary_path = CHAT_HISTORY_FILE.with_suffix(".tmp")
    try:
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(CHAT_HISTORY_FILE)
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
if st.sidebar.button("＋ New chat", use_container_width=True):
    if has_user_message(current_chat):
        new_id = str(uuid4())
        st.session_state.chats[new_id] = create_chat()
        st.session_state.current_chat_id = new_id
        save_chats()
    st.rerun()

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

with st.sidebar.expander("Evaluation"):
    st.caption("The built-in benchmark expects the original two PDF filenames. Edit evaluation.py for your corpus.")
    if st.button("Run evaluation", disabled=prompt.qa_chain is None):
        from evaluation import run_benchmark

        try:
            with st.spinner("Running live evaluation questions..."):
                rows, fallback_rows, summary = run_benchmark()
            st.session_state.evaluation = (rows, fallback_rows, summary)
        except (APIError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Evaluation failed: {exc}")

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
if pending_follow_up is not None:
    user_input = pending_follow_up

if user_input:
    current_chat["messages"].append(HumanMessage(content=user_input))
    if current_chat["title"] == "New chat":
        current_chat["title"] = user_input[:40] + ("..." if len(user_input) > 40 else "")
    save_chats()

    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching your documents and generating an answer..."):
            try:
                result = handle_user_query(user_input, current_chat["messages"][:-1])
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
