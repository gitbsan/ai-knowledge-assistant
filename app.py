import json
import math
import os

import ollama
import streamlit as st
from pypdf import PdfReader

# ---------------- Settings ----------------
CHAT_MODEL = "qwen2.5:7b"          # must match `ollama list`
EMBED_MODEL = "nomic-embed-text"   # the embedding model you pulled
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vector_store.json")
COLLECTION = "knowledge_base"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
FREE_CHAT = "Chat freely (no documents)"
AUTO = "Auto (follow my request)"
# Output types: (number of chunks to retrieve, instruction for the model)
MODES = {
    AUTO: (
        6,
        "Do exactly what the user request asks, using only the context. "
        "If it asks for quiz questions, write multiple-choice questions "
        "(options A, B, C, D) with an answer key. If it asks a question, "
        "answer it directly and briefly. Do not summarize unless asked.",
    ),
    FREE_CHAT: (
        0,
        "Answer the question clearly using only the context.",
    ),
    "Answer my question": (
        4,
        "Answer the question clearly using only the context.",
    ),
    "Summarize the document": (
        8,
        "Summarize the main points of the context as a short list of headings "
        "with bullet points.",
    ),
    "Study notes + 5 MCQs": (
        8,
        "Write short study notes from the context, then 5 multiple-choice "
        "questions (options A, B, C, D) and an answer key at the end.",
    ),
}


# ---------------- Database helpers ----------------
class SimpleStore:
    """Small vector store: keeps chunks and embeddings in one JSON file."""

    def __init__(self, path):
        self.path = path
        self.items = []
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.items = json.load(f)
            except Exception:
                self.items = []

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.items, f)

    def count(self):
        return len(self.items)

    def get(self, include=None):
        return {"metadatas": [i["meta"] for i in self.items]}

    def delete(self, where=None):
        if where:
            key, val = next(iter(where.items()))
            self.items = [i for i in self.items if i["meta"].get(key) != val]
            self._save()

    def add(self, ids, documents, metadatas, embeddings):
        for i, d, m, e in zip(ids, documents, metadatas, embeddings):
            self.items.append({"id": i, "doc": d, "meta": m, "emb": e})
        self._save()

    def query(self, query_embeddings, n_results):
        q = query_embeddings[0]
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        scored = []
        for it in self.items:
            e = it["emb"]
            en = math.sqrt(sum(x * x for x in e)) or 1.0
            score = sum(a * b for a, b in zip(q, e)) / (qn * en)  # cosine similarity
            scored.append((score, it))
        scored.sort(key=lambda s: s[0], reverse=True)
        top = [it for _, it in scored[:n_results]]
        return {
            "documents": [[i["doc"] for i in top]],
            "metadatas": [[i["meta"] for i in top]],
        }

    def delete_collection(self, name=None):
        self.items = []
        self._save()


@st.cache_resource
def get_client():
    return SimpleStore(DB_PATH)


def get_collection():
    return get_client()


def embed(texts):
    result = ollama.embed(model=EMBED_MODEL, input=texts)
    return result["embeddings"]


def extract_pages(uploaded_file):
    """Return a list of (page_number, text) from a PDF or TXT file."""
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
    return [(1, text)]


def chunk_text(text):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if len(c.strip()) > 20]


def index_file(uploaded_file):
    """Split a file into chunks, embed them and store them. Returns chunk count."""
    name = uploaded_file.name
    docs, metas, ids = [], [], []
    for page_no, text in extract_pages(uploaded_file):
        for i, chunk in enumerate(chunk_text(text)):
            docs.append(chunk)
            metas.append({"source": name, "page": page_no})
            ids.append(f"{name}-p{page_no}-c{i}")

    if not docs:
        return 0  # no readable text (for example a scanned PDF)

    col = get_collection()
    col.delete(where={"source": name})  # re-uploading replaces the old version
    for start in range(0, len(docs), 32):
        batch = slice(start, start + 32)
        col.add(
            ids=ids[batch],
            documents=docs[batch],
            metadatas=metas[batch],
            embeddings=embed(docs[batch]),
        )
    return len(docs)


def retrieve(question, k):
    col = get_collection()
    if col.count() == 0:
        return [], []
    result = col.query(
        query_embeddings=embed([question]),
        n_results=min(k, col.count()),
    )
    return result["documents"][0], result["metadatas"][0]


def stream_answer(messages):
    for chunk in ollama.chat(model=CHAT_MODEL, messages=messages, stream=True):
        yield chunk["message"]["content"]


# ---------------- Page ----------------
st.set_page_config(page_title="AI Knowledge Assistant", page_icon="🧠", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- Sidebar ----------------
with st.sidebar:
    st.title(" AI Knowledge Assistant")
    st.caption(f"Local model: {CHAT_MODEL} via Ollama")

    st.subheader(" Ingest Documents")
    files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if st.button(" Process & Index Documents", use_container_width=True):
        if not files:
            st.error("Please upload at least one file first.")
        else:
            for f in files:
                with st.spinner(f"Indexing {f.name}..."):
                    try:
                        count = index_file(f)
                        if count == 0:
                            st.warning(f"No readable text found in {f.name}.")
                        else:
                            st.success(f"{f.name}: {count} chunks indexed")
                    except Exception as e:
                        st.error(
                            f"Could not index {f.name}. Is Ollama running and is "
                            f"'{EMBED_MODEL}' downloaded? Details: {e}"
                        )

    st.subheader("Output type")
    mode = st.selectbox("What should the AI produce?", list(MODES.keys()))
    pasted_text = st.text_area(
        "Or paste text to use as the source (optional)",
        height=150,
        help="If this box has text, the AI answers only from it. Clear it to use documents or free chat.",
    )
    st.subheader("Active Knowledge Base")
    data = get_collection().get(include=["metadatas"])
    sources = sorted({m["source"] for m in data["metadatas"]})
    if sources:
        for s in sources:
            st.markdown(f" `{s}`")
    else:
        st.caption("No documents indexed yet.")

    if st.button("🗑️ Clear Vector Database", use_container_width=True):
        get_client().delete_collection(COLLECTION)
        st.session_state.messages = []
        st.rerun()

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------- Main chat area ----------------
st.header("Ask questions about your documents")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources used"):
                for s in m["sources"]:
                    st.write(s)

user_input = st.chat_input("Type your message...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            k, instruction = MODES[mode]
            pasted = pasted_text.strip()
            sources = []
            context = ""
            grounded = True   # True = answer only from a source
            ready = True

            if pasted:
                context = pasted
                sources = ["Pasted text"]
            elif mode == FREE_CHAT:
                grounded = False
            elif get_collection().count() == 0:
                ready = False
                notice = (
                    "Please upload and index a document first, paste some text, "
                    "or switch the output type to 'Chat freely'."
                )
                st.markdown(notice)
                st.session_state.messages.append({"role": "assistant", "content": notice})
            else:
                docs, metas = retrieve(user_input, k)
                context = "\n\n".join(
                    f"[{m['source']}, page {m['page']}]\n{d}" for d, m in zip(docs, metas)
                )
                sources = sorted({f"{m['source']} (page {m['page']})" for m in metas})

            if ready:
                if grounded:
                    system = (
                        "You are a document assistant. Use ONLY the context provided. "
                        "If the answer is not in the context, reply exactly: "
                        "'I could not find this in the provided text.' "
                        "Never use outside knowledge."
                    )
                    prompt = (
                        f"{instruction}\n\nUser request: {user_input}\n\n"
                        f"CONTEXT:\n{context}"
                    )
                    messages = [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ]
                else:
                    history = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[-10:]
                    ]
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are a helpful, friendly assistant. Answer clearly "
                                "and simply. If you are not sure, say so."
                            ),
                        }
                    ] + history

                placeholder = st.empty()
                reply = ""
                for piece in stream_answer(messages):
                    reply += piece
                    placeholder.markdown(reply + "▌")
                placeholder.markdown(reply)


                if sources:
                    with st.expander("Sources used"):
                        for s in sources:
                            st.write(s)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "sources": sources}
                )
        except Exception as e:
            st.error(
                "Something went wrong. Check that the Ollama app is running and "
                f"the models are downloaded. Details: {e}"
            )

st.caption("AI answers can be wrong. Check important facts in the original source.")