"""Streamlit chat app for the College Knowledge Assistant.

Run with:  streamlit run app.py
"""
import json
import time
from pathlib import Path

import streamlit as st

from src.pipeline import Assistant, ROOT

LOG_DIR = ROOT / "logs"
UPLOAD_DIR = ROOT / "data" / "uploaded"
LOG_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="College Knowledge Assistant", page_icon="🎓", layout="wide")


@st.cache_resource
def get_assistant(mode, chunk_words, k, threshold, provider, version):
    folders = [ROOT / "data" / "sample_docs", UPLOAD_DIR]
    return Assistant(folders=folders, mode=mode, chunk_words=chunk_words, k=k,
                     threshold=threshold, provider=provider)


def log(name, record):
    record["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_DIR / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------- sidebar ----------------
st.sidebar.title("Settings")
mode = st.sidebar.selectbox("Retrieval", ["hybrid", "bm25", "tfidf"], index=0)
k = st.sidebar.slider("Passages used (k)", 1, 6, 3)
threshold = st.sidebar.slider("Confidence threshold", 0.0, 0.6, 0.20, 0.01)
chunk_words = st.sidebar.select_slider("Chunk size (words)", [40, 80, 120, 200, 250], value=120)
provider = st.sidebar.selectbox("Answer generator", ["none", "ollama", "anthropic"],
                                help="'none' = extractive baseline. Others need LLM_MODEL set in the environment.")
include_old = st.sidebar.checkbox("Include superseded documents", value=False)
st.sidebar.caption("Demo uses FICTIONAL sample documents. Replace them with your real, permitted college documents.")

if "version" not in st.session_state:
    st.session_state.version = 0
assistant = get_assistant(mode, chunk_words, k, threshold, provider, st.session_state.version)

tab_chat, tab_admin = st.tabs(["Ask", "Admin"])

# ---------------- chat ----------------
with tab_chat:
    st.title("🎓 College Knowledge Assistant")
    st.caption("Answers come only from the college documents, with citations. Verify important matters with the office.")
    question = st.chat_input("Ask about attendance, fees, exams, hostel, transport...")
    if question:
        with st.chat_message("user"):
            st.write(question)
        result = assistant.ask(question, include_superseded=True if include_old else None)
        log("queries.jsonl", {"question": question, "abstained": result["abstained"],
                              "confidence": round(result["confidence"], 3),
                              "sources": [s["chunk_id"] for s in result["sources"]]})
        with st.chat_message("assistant"):
            st.write(result["answer"])
            st.caption(f"Confidence {result['confidence']:.2f}" + ("" if result["citations_ok"] else " | citation check failed"))
            if not result["abstained"]:
                for n, s in enumerate(result["sources"], 1):
                    status = " (SUPERSEDED)" if s["status"] == "superseded" else ""
                    with st.expander(f"[{n}] {s['title']} | {s['section']} | {s['date']}{status}"):
                        st.write(s["text"])
            c1, c2, _ = st.columns([1, 1, 8])
            if c1.button("👍", key=f"up-{time.time()}"):
                log("feedback.jsonl", {"question": question, "rating": 1})
            if c2.button("👎", key=f"down-{time.time()}"):
                log("feedback.jsonl", {"question": question, "rating": -1})

# ---------------- admin ----------------
with tab_admin:
    st.subheader("Documents")
    st.write(f"{len(assistant.docs)} documents, {len(assistant.chunks)} chunks indexed.")
    st.dataframe([{"title": d.title, "type": d.doc_type, "date": d.date, "status": d.status} for d in assistant.docs])
    uploaded = st.file_uploader("Upload documents (txt, md, pdf, docx)", accept_multiple_files=True)
    if uploaded and st.button("Save and re-index"):
        for f in uploaded:
            (UPLOAD_DIR / f.name).write_bytes(f.getvalue())
        st.session_state.version += 1
        st.rerun()
    st.subheader("Unanswered questions (documents may be missing)")
    path = LOG_DIR / "queries.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        st.dataframe([r for r in rows if r["abstained"]][-50:])
    else:
        st.info("No questions logged yet.")
    st.caption("Logs contain only the question text and retrieval info. Never type personal data into the assistant.")
