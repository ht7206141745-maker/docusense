"""Run with streamlit run app.py from the project directory."""
import os
import re
from pathlib import Path

import streamlit as st
import chromadb
from dotenv import load_dotenv

from rag_project.data_loader import FORMATS
from rag_project.embeddings import create_encoder
from rag_project.rag_pipeline import REFUSAL, answer_lines, create_llm, location
from rag_project.retriever import resolve_question, retrieve
from rag_project.vector_store import VectorStore

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Folio · Document assistant", page_icon="📖", layout="centered")


@st.cache_resource
def encoder():
    return create_encoder()


@st.cache_resource
def database():
    # Initialize Chroma once, even when multiple browser sessions start together.
    os.environ.setdefault("TOKIO_WORKER_THREADS", "2")
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    return chromadb.EphemeralClient()


def api_key():
    if os.getenv("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    try:
        return st.secrets.get("GROQ_API_KEY")
    except FileNotFoundError:
        return None


def show_evidence(answer, hits):
    cited = sorted({int(i) for i in re.findall(r"\[(\d+)\]", answer)})
    if cited:
        with st.expander("Read supporting passages"):
            for i in cited:
                hit = hits[i - 1]
                st.text(f"[{i}] {location(hit['location'])}")
                st.text(hit["text"])


if "library" not in st.session_state:
    st.session_state.library = VectorStore(encoder(), database())
    st.session_state.turns = []
library = st.session_state.library
turns = st.session_state.turns


def index(name, data):
    try:
        status = library.put(name, data)
        if status != "Already indexed":
            turns.clear()
        st.caption(f"{status} · {name}")
    except ValueError as error:
        # Parser exceptions may contain extracted content. Show only our own messages.
        if type(error) is ValueError and error.args and str(error).startswith(
            ("Choose ", "The expanded ", "Use an unlocked ", "No readable ", "Remove a ", "This file ", "Another file ")
        ):
            st.warning(str(error))
        else:
            st.warning(f"Could not read {name}. Check the file format.")
    except Exception:
        st.error(f"Could not index {name}. Check the file and model download, then retry.")


with st.sidebar:
    st.header("Document library")
    uploads = st.file_uploader("Add documents", type=FORMATS, accept_multiple_files=True)
    if st.button("Index selected files", disabled=not uploads, type="primary"):
        with st.spinner("Reading and indexing documents…"):
            for item in uploads:
                index(Path(item.name).name, item.getvalue())
    if st.button("Load demo library"):
        with st.spinner("Indexing the demo…"):
            for path in sorted((ROOT / "examples").glob("*.txt")):
                index(path.name, path.read_bytes())
    if (ROOT / "data").is_dir() and st.button("Sync local data folder"):
        with st.spinner("Checking local documents…"):
            paths = {p.relative_to(ROOT).as_posix(): p for p in (ROOT / "data").rglob("*")
                     if p.is_file() and "vector_store" not in p.parts
                     and p.suffix.lower()[1:] in FORMATS}
            for name in list(library.files):
                if name.startswith("data/") and name not in paths:
                    library.remove(name)
                    turns.clear()
            for name, path in sorted(paths.items()):
                try:
                    index(name, path.read_bytes())
                except OSError:
                    st.warning(f"Could not open {name}. Retry when the file is available.")
    st.divider()
    st.caption(f"{len(library.files)} documents · {sum(f.count for f in library.files.values())} passages")
    if library.files:
        selected = st.selectbox("Manage document", sorted(library.files))
        if st.button("Remove from library"):
            library.remove(selected)
            turns.clear()
            st.rerun()
    st.caption("Your library lasts for this browser session. Asking a question sends the question and matching passages to Groq.")

st.title("Folio")
st.subheader("Ask your documents")
if not library.files:
    st.info("Add files in the sidebar, or load the demo and ask “How long can I borrow a book?”")
elif not turns:
    st.caption("Ask a question, then open its supporting passages to check the answer.")
for turn in turns:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        show_evidence(turn["answer"], turn["hits"])

def queue_question(text=None):
    st.session_state.pending = text or st.session_state.question_input


if turns:
    left, right = st.columns(2)
    if turns[-1]["answer"] != REFUSAL:
        left.button("Explain further", on_click=queue_question,
                    args=("Explain further using the documents.",))
    if right.button("Clear chat"):
        turns.clear()
        st.rerun()

st.chat_input("Ask about your documents", disabled=not library.files, max_chars=600,
              key="question_input", on_submit=queue_question)
question = st.session_state.pop("pending", None)
if question:
    question = question.strip()
    if not question:
        st.stop()
    prior = turns[-1]["topic"] if turns and turns[-1]["answer"] != REFUSAL else ""
    query = resolve_question(question, prior)
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            hits = retrieve(library, query)
            key = api_key() if hits else None
            if hits and not key:
                st.warning("Add GROQ_API_KEY in Streamlit secrets or the local .env file to generate answers.")
                st.stop()
            output = st.write_stream(answer_lines(query, hits, create_llm(key) if hits else None))
        except Exception:
            st.error("Answer unavailable. Check the model download, Groq key, connection or rate limit, then retry.")
            st.stop()
    turns.append({"question": question, "topic": prior if query != question else question,
                  "answer": output, "hits": hits})
    del turns[:-20]
    st.rerun()
