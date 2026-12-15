"""
Streamlit PDF RAG application.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

The app answers questions using only text retrieved from the uploaded PDF.
Scanned/image-only pages are skipped because this version does not include OCR.
"""

from typing import List, Tuple

import numpy as np

# FAISS is optional: some Streamlit Cloud environments cannot load its native
# library. In that case, use a small NumPy cosine-similarity index instead.
try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except (ImportError, OSError):
    faiss = None
    FAISS_AVAILABLE = False
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ----------------------------- Page configuration -----------------------------

st.set_page_config(
    page_title="PDF Question Answering (RAG)",
    page_icon="ðŸ“š",
    layout="wide",
)

st.title("ðŸ“š Ask Questions About a PDF")
st.caption(
    "Upload a PDF, then ask questions. Answers are grounded in the retrieved "
    "document text and include page references."
)


# ------------------------------- Configuration --------------------------------

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "llama-3.1-8b-instant"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
RETRIEVAL_K = 4


# ------------------------------- Cached models --------------------------------

@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedding_model() -> SentenceTransformer:
    """Load the embedding model once per Streamlit server process."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


class NumpyVectorIndex:
    """Small FAISS-compatible fallback based on normalized NumPy vectors."""

    def __init__(self) -> None:
        self.vectors = np.empty((0, 0), dtype="float32")

    def add(self, vectors: np.ndarray) -> None:
        self.vectors = np.asarray(vectors, dtype="float32")

    def search(self, query_vectors: np.ndarray, k: int):
        scores = np.asarray(query_vectors, dtype="float32") @ self.vectors.T
        # Return results from highest to lowest similarity.
        order = np.argsort(-scores, axis=1)[:, :k]
        best_scores = np.take_along_axis(scores, order, axis=1)
        return best_scores, order.astype("int64")


@st.cache_resource(show_spinner="Building the PDF search index...")
def build_faiss_index(
    file_bytes: bytes,
    file_name: str,
) -> Tuple[object, List[str]]:
    """
    Extract, chunk, embed, and index a PDF.

    Streamlit caches this result using both file_bytes and file_name.
    A different upload therefore creates a new index; repeated questions
    about the same upload reuse the existing index.
    """
    del file_name  # Included in the cache key, even though extraction needs only bytes.

    # Read pages individually so a blank or unreadable page does not stop processing.
    reader = PdfReader(__import__("io").BytesIO(file_bytes))
    page_texts: List[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            # A problematic page is skipped rather than crashing the whole PDF.
            continue

        # Empty pages commonly include scanned pages without an OCR text layer.
        if text:
            page_texts.append(f"[Page {page_number}]\n{text}")

    if not page_texts:
        raise ValueError(
            "No extractable text was found. This PDF may contain only scanned "
            "images; please use a text-based PDF."
        )

    # Split each page's text into overlapping character chunks. Keeping pages
    # separate ensures each chunk has an accurate [Page X] citation.
    chunks: List[str] = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for page_text in page_texts:
        # Preserve the page marker in every chunk from that page.
        marker, _, body = page_text.partition("\n")
        if not body.strip():
            continue

        start = 0
        while start < len(body):
            piece = body[start : start + CHUNK_SIZE].strip()
            if piece:
                chunks.append(f"{marker}\n{piece}")
            if start + CHUNK_SIZE >= len(body):
                break
            start += step

    if not chunks:
        raise ValueError("The PDF did not contain any usable text chunks.")

    model = load_embedding_model()

    # Normalized embeddings allow inner-product similarity to act as cosine
    # similarity. Convert to float32 because FAISS expects that data type.
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    if FAISS_AVAILABLE:
        # FAISS provides fast vector search when its native library is available.
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
    else:
        # NumPy fallback prevents an import-time crash on platforms where FAISS
        # cannot be installed or its native library cannot be loaded.
        index = NumpyVectorIndex()
        index.add(embeddings)

    return index, chunks


# --------------------------------- Retrieval -----------------------------------

def retrieve_chunks(
    question: str,
    index: object,
    chunks: List[str],
    model: SentenceTransformer,
    k: int = RETRIEVAL_K,
) -> List[str]:
    """Return up to k most similar chunks for the user's question."""
    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    actual_k = min(k, len(chunks))
    _scores, indices = index.search(query_vector, actual_k)

    return [chunks[i] for i in indices[0] if i >= 0]


# --------------------------------- Generation ---------------------------------

SYSTEM_PROMPT = """You are a careful PDF question-answering assistant.

Rules:
1. Answer using ONLY the information in the retrieved context below.
2. Do not use outside knowledge, assumptions, or previous chat messages.
3. Cite the relevant page marker exactly as [Page X] in your answer.
4. If the retrieved context does not contain enough information to answer,
   respond exactly with:
   "I could not find this information in the uploaded document"
5. If only part of the answer is supported, give only that supported part and
   clearly state what could not be found.
6. Never invent page numbers, quotations, facts, or citations.
"""


def generate_answer(question: str, retrieved_chunks: List[str], api_key: str) -> str:
    """Ask Groq to answer from the retrieved chunks only."""
    client = Groq(api_key=api_key)

    context = "\n\n---\n\n".join(retrieved_chunks)
    user_prompt = (
        "Retrieved context from the uploaded PDF:\n\n"
        f"{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the retrieved context and follow all system rules."
    )

    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    return response.choices[0].message.content or (
        "I could not find this information in the uploaded document"
    )


# ----------------------------------- Sidebar -----------------------------------

with st.sidebar:
    st.header("âš™ï¸ Settings")

    uploaded_pdf = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        help="Text-based PDFs are supported. Scanned PDFs need OCR before upload.",
    )

    # Prefer Streamlit Cloud secrets. A sidebar entry is provided as a fallback.
    try:
        secret_api_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        # st.secrets may be unavailable when no secrets file is configured.
        secret_api_key = ""

    groq_api_key = st.text_input(
        "Groq API key",
        value=secret_api_key,
        type="password",
        help=(
            "The app first checks st.secrets['GROQ_API_KEY']. "
            "You can also enter a key here for this session."
        ),
    )

    st.caption(
        "For Streamlit Cloud, add GROQ_API_KEY to the app's Secrets settings."
    )


# -------------------------------- Main app flow -------------------------------

if uploaded_pdf is None:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

# Read bytes once. The filename and bytes are both part of the index cache key.
pdf_bytes = uploaded_pdf.getvalue()
if not pdf_bytes:
    st.warning("The uploaded file is empty. Please choose another PDF.")
    st.stop()

try:
    with st.spinner("Preparing your PDF for searching..."):
        faiss_index, document_chunks = build_faiss_index(
            pdf_bytes,
            uploaded_pdf.name,
        )
        embedding_model = load_embedding_model()
except Exception as exc:
    st.error(f"Could not process this PDF: {exc}")
    st.stop()

st.success(
    f"PDF ready: **{uploaded_pdf.name}** Â· "
    f"{len(document_chunks)} searchable text chunks"
)
if FAISS_AVAILABLE:
    st.caption("Vector search: FAISS")
else:
    st.info(
        "FAISS could not be loaded in this environment, so the app is using "
        "NumPy vector search instead. The PDF Q&A features will still work."
    )

if "messages" not in st.session_state:
    # Each assistant item stores its answer and the exact retrieved chunks
    # so the classroom expander remains available during later reruns.
    st.session_state.messages = []

# Display existing conversation.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("retrieved_chunks") is not None:
            with st.expander("ðŸ” View Retrieved RAG Chunks"):
                for number, chunk in enumerate(message["retrieved_chunks"], start=1):
                    st.markdown(f"**Retrieved chunk {number}**")
                    st.code(chunk, language="text")

# Accept a new question.
question = st.chat_input("Ask a question about the uploaded PDF...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not groq_api_key:
            answer = "Please add your GROQ_API_KEY in the sidebar or Streamlit secrets."
            retrieved = []
            st.warning(answer)
        else:
            try:
                with st.spinner("Searching the PDF and writing an answer..."):
                    retrieved = retrieve_chunks(
                        question,
                        faiss_index,
                        document_chunks,
                        embedding_model,
                        k=RETRIEVAL_K,
                    )

                    if not retrieved:
                        answer = (
                            "I could not find this information in the uploaded document"
                        )
                    else:
                        answer = generate_answer(
                            question,
                            retrieved,
                            groq_api_key,
                        )

                st.markdown(answer)

            except Exception as exc:
                answer = f"Something went wrong while answering: {exc}"
                retrieved = []
                st.error(answer)

        with st.expander("ðŸ” View Retrieved RAG Chunks"):
            if retrieved:
                for number, chunk in enumerate(retrieved, start=1):
                    st.markdown(f"**Retrieved chunk {number}**")
                    st.code(chunk, language="text")
            else:
                st.caption("No chunks were retrieved for this response.")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "retrieved_chunks": retrieved,
        }
    )
