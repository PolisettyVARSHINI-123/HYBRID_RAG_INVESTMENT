"""
Invest Telangana Global Summit 2026
Hybrid RAG Research Assistant

Run with:  streamlit run app.py
"""

import logging
from pathlib import Path

import streamlit as st

from src.config import settings, validate_settings
from src.retrieval import HybridRetriever
from src.qa import generate_answer


# ==================================================
# 1. PAGE CONFIGURATION (must be the first Streamlit call)
# ==================================================

st.set_page_config(
    page_title="Invest Telangana | AI Research Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# 2. LOGGING
# ==================================================

# Only warnings and errors are printed in the terminal.
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Silence noisy third-party libraries (HTTP requests, Gemini retries, FAISS, etc.)
for _noisy in (
    "faiss", "faiss.loader", "httpx", "httpcore", "urllib3",
    "google_genai", "google.genai", "google.auth", "tenacity",
    "langchain", "langchain_core", "langchain_google_genai",
):
    logging.getLogger(_noisy).setLevel(logging.ERROR)
logging.getLogger("asyncio").setLevel(logging.CRITICAL)


# ==================================================
# 3. PROJECT PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

PDF_FILE = PROJECT_DIR / "data" / "Invest Telangana Global Summit 2026 Report.pdf"

INDEX_DIR = PROJECT_DIR / "storage" / "faiss_index"
INDEX_FILE = INDEX_DIR / "index.faiss"
METADATA_FILE = INDEX_DIR / "index.pkl"

EXAMPLE_QUESTIONS = [
    "What are the key investment highlights of the summit?",
    "Which industries received the most investment commitments?",
    "What infrastructure projects were announced?",
    "What policies were highlighted to attract investors?",
]


# ==================================================
# 4. STYLING
# ==================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp, [data-testid="stMarkdownContainer"], .stButton button, textarea {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .stApp { background-color: #F4F7FB; }
    .block-container { padding-top: 1.5rem; padding-bottom: 6rem; max-width: 1200px; }

    /* Hide default Streamlit chrome */
    #MainMenu, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
    .stDeployButton, footer { display: none !important; }
    [data-testid="stHeader"] { background-color: transparent; }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] { background-color: #0F1E33; border-right: 1px solid #1E3350; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span, [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #E2E8F0; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #94A3B8; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.10) !important; }
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background-color: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 10px;
    }
    [data-testid="stSidebar"] .stButton button {
        width: 100%; background-color: #087F8C; color: white;
        border: none; border-radius: 8px; font-weight: 600;
    }
    [data-testid="stSidebar"] .stButton button p { color: white !important; }
    .brand { color: #FFFFFF; font-size: 21px; font-weight: 800; letter-spacing: -0.01em; }
    .section-label {
        font-size: 11.5px; font-weight: 700; letter-spacing: 0.09em;
        text-transform: uppercase; color: #64748B; margin: 6px 0 10px 0;
    }
    [data-testid="stSidebar"] .section-label { color: #8FB4D9; }
    .status-row {
        display: flex; align-items: center; gap: 10px;
        font-size: 13.5px; color: #E2E8F0; margin: 7px 0;
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
    .dot.ok  { background: #22C55E; box-shadow: 0 0 0 3px rgba(34,197,94,0.22); }
    .dot.bad { background: #EF4444; box-shadow: 0 0 0 3px rgba(239,68,68,0.22); }

    /* ---------- Hero banner ---------- */
    .hero {
        background: linear-gradient(135deg, #0F1E33 0%, #174A7E 62%, #087F8C 100%);
        border-radius: 16px; padding: 30px 34px; margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(15,30,51,0.18);
    }
    .hero-eyebrow {
        color: #7DD3DC; font-size: 12px; font-weight: 700;
        letter-spacing: 0.14em; margin-bottom: 8px;
    }
    .hero-title { color: #FFFFFF; font-size: 32px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.2; }
    .hero-sub { color: #CBD5E1; font-size: 15px; line-height: 1.6; margin-top: 10px; max-width: 760px; }

    /* ---------- Main area text ---------- */
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] li { color: #334155; }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] h3 { color: #0F2A47 !important; }
    [data-testid="stMain"] [data-testid="stCaptionContainer"] { color: #64748B; }
    [data-testid="stMain"] [data-testid="stSpinner"] { color: #334155; }
    [data-testid="stMain"] hr { border-color: #E2E8F0 !important; }

    /* ---------- Metric cards ---------- */
    [data-testid="stMetric"] {
        background-color: #FFFFFF; padding: 18px 20px; border-radius: 12px;
        border: 1px solid #E2E8F0; border-left: 4px solid #087F8C;
        box-shadow: 0 1px 2px rgba(15,23,42,0.05);
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
        color: #64748B !important; font-size: 12.5px; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.05em;
    }
    [data-testid="stMetricValue"] { color: #0F2A47 !important; font-weight: 700; }

    /* ---------- Suggested question cards ---------- */
    [data-testid="stMain"] .stButton button {
        width: 100%; justify-content: flex-start; text-align: left;
        background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
        padding: 14px 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
        transition: all 0.15s ease;
    }
    [data-testid="stMain"] .stButton button p { color: #174A7E !important; font-weight: 600; }
    [data-testid="stMain"] .stButton button:hover {
        border-color: #087F8C; background-color: #F0FAFB;
        box-shadow: 0 4px 12px rgba(8,127,140,0.12);
    }

    /* ---------- Chat ---------- */
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
        padding: 16px 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    }
    [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color: #1E293B; line-height: 1.65; }
    [data-testid="stMain"] [data-testid="stExpander"] {
        background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px;
    }
    [data-testid="stMain"] [data-testid="stExpander"] summary p { color: #174A7E !important; font-weight: 600; }

    /* Chat input + bottom bar */
    [data-testid="stBottom"], [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] { background-color: #F4F7FB !important; }
    [data-testid="stChatInput"], [data-testid="stChatInput"] > div {
        background-color: #FFFFFF !important; border-radius: 14px;
    }
    [data-testid="stChatInput"] { border: 1px solid #CBD5E1; box-shadow: 0 2px 8px rgba(15,23,42,0.06); }
    [data-testid="stChatInput"]:focus-within { border-color: #087F8C; }
    [data-testid="stChatInput"] textarea { background-color: #FFFFFF !important; color: #1E293B !important; }
    [data-testid="stChatInput"] textarea::placeholder { color: #64748B !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 5. HELPERS
# ==================================================

@st.cache_resource(show_spinner="Loading Hybrid RAG system...")
def load_retriever(top_k: int) -> HybridRetriever:
    """Build the retriever once per top_k value and reuse it across reruns."""
    validate_settings()
    return HybridRetriever(top_k=top_k)


def initialise_rag(top_k: int) -> HybridRetriever:
    """Check that all required files exist, then load the retriever."""
    if not PDF_FILE.is_file():
        raise FileNotFoundError(f"Report PDF not found: {PDF_FILE}")

    if not INDEX_FILE.is_file():
        raise FileNotFoundError(
            "FAISS index not found. Run `python -m src.ingest` first."
        )

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(
            "FAISS metadata not found. Run `python -m src.ingest` first."
        )

    return load_retriever(top_k)


def read_document(document):
    """Return (text, metadata) from a LangChain Document or a plain dict."""
    if isinstance(document, dict):
        text = document.get("page_content") or document.get("text") or ""
        return text, document.get("metadata") or {}

    text = getattr(document, "page_content", None) or str(document)
    return text, getattr(document, "metadata", None) or {}


def parse_result(result):
    """
    Normalise whatever generate_answer() returns into (answer, sources).
    Supports: str, dict, (answer, sources) tuple, or an object with attributes.
    """
    if isinstance(result, str):
        return result, []

    if isinstance(result, dict):
        answer = (
            result.get("answer")
            or result.get("result")
            or result.get("response")
            or ""
        )
        sources = (
            result.get("sources")
            or result.get("documents")
            or result.get("source_documents")
            or result.get("context")
            or []
        )
        return str(answer), list(sources)

    if isinstance(result, (tuple, list)) and len(result) == 2:
        return str(result[0]), list(result[1] or [])

    if hasattr(result, "answer"):
        sources = getattr(result, "sources", None) or getattr(result, "documents", [])
        return str(result.answer), list(sources or [])

    return str(result), []


def display_sources(documents):
    """Show retrieved chunks inside an expander."""
    if not documents:
        st.caption("No source documents were retrieved.")
        return

    with st.expander("View retrieved sources"):
        for number, document in enumerate(documents, start=1):
            content, metadata = read_document(document)

            page = metadata.get("page")
            page_text = f"Page {page + 1}" if isinstance(page, int) else "Page not available"

            source = metadata.get("source", "Invest Telangana Report")
            chunk_id = metadata.get("chunk_id", number)

            st.markdown(f"**Source {number} | Chunk {chunk_id}**")
            st.caption(f"{Path(str(source)).name}  •  {page_text}")

            content = content.strip()
            st.write(content[:1200] + ("..." if len(content) > 1200 else ""))

            if number < len(documents):
                st.divider()


def section_label(text: str):
    """Small uppercase section title (sidebar and main area)."""
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def ask_example(question: str):
    """Button callback: queue an example question for the next run."""
    st.session_state.pending_question = question


# ==================================================
# 6. SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ==================================================
# 7. SIDEBAR (part 1: info + retrieval slider)
# ==================================================
# The slider must be created BEFORE the retriever is loaded,
# so the chosen value is actually used.

with st.sidebar:
    st.markdown('<div class="brand">Invest Telangana</div>', unsafe_allow_html=True)
    st.caption("AI RESEARCH WORKSPACE")
    st.markdown("**GLOBAL SUMMIT 2026**")
    st.divider()

    section_label("Knowledge Base")
    st.markdown("Invest Telangana Global Summit 2026 Report")
    st.caption("Fixed project PDF document")
    st.divider()

    section_label("AI Configuration")
    st.caption("Generation Model")
    st.markdown(f"**{settings.chat_model}**")
    st.caption("Embedding Model")
    st.markdown(f"**{settings.embedding_model}**")
    st.divider()

    section_label("Retrieval Settings")
    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=10,
        value=max(1, min(settings.top_k, 10)),
        step=1,
    )
    st.caption("FAISS + BM25 + Reciprocal Rank Fusion")
    st.divider()


# ==================================================
# 8. INITIALISE RAG
# ==================================================

retriever = None
rag_ready = False
rag_error = None

try:
    retriever = initialise_rag(top_k)
    rag_ready = True
    logger.debug("Hybrid RAG initialised (top_k=%s).", top_k)
except Exception as error:
    logger.exception("RAG initialisation failed.")
    rag_error = str(error)

indexed_chunks = len(getattr(retriever, "documents", []) or []) if rag_ready else 0


# ==================================================
# 9. SIDEBAR (part 2: status + tools)
# ==================================================

with st.sidebar:
    section_label("Document Status")

    for label, path in [
        ("PDF document", PDF_FILE),
        ("FAISS vector index", INDEX_FILE),
        ("FAISS metadata", METADATA_FILE),
    ]:
        ok = path.is_file()
        st.markdown(
            f'<div class="status-row"><span class="dot {"ok" if ok else "bad"}"></span>'
            f'{label} {"available" if ok else "missing"}</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    section_label("RAG Pipeline")
    with st.expander("View pipeline components"):
        st.markdown(
            """
            **1. Document Processing**
            - PDF loading
            - Fixed-size chunking

            **2. Hybrid Retrieval**
            - FAISS semantic search
            - BM25 keyword search
            - Reciprocal Rank Fusion

            **3. Answer Generation**
            - Google Gemini
            - Context-grounded answers
            - Source page references
            """
        )

    st.divider()

    section_label("Index")
    if rag_ready:
        st.markdown(f'<div class="status-row"><span class="dot ok"></span>Vector database ready · {indexed_chunks} chunks</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-row"><span class="dot bad"></span>Index is not ready</div>', unsafe_allow_html=True)

    st.divider()

    section_label("Workspace")
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.divider()
    st.caption("Invest Telangana Global Summit 2026")


# ==================================================
# 10. MAIN HEADER
# ==================================================

st.markdown(
    '<div class="hero">'
    '<div class="hero-eyebrow">INVESTMENT INTELLIGENCE</div>'
    '<div class="hero-title">Invest Telangana Global Summit 2026</div>'
    '<div class="hero-sub">Ask questions about investment opportunities, industries, '
    'infrastructure and policies covered in the official summit report. '
    'Every answer is grounded in the document and cites its source pages.</div>'
    '</div>',
    unsafe_allow_html=True,
)


# ==================================================
# 11. ERROR STATE
# ==================================================

if not rag_ready:
    st.error("Unable to initialise the Hybrid RAG system.")
    st.warning(
        "Check your Google API key, PDF document, FAISS index, "
        "and project configuration."
    )
    if rag_error:
        with st.expander("Technical details"):
            st.code(rag_error)
    st.stop()


# ==================================================
# 12. DASHBOARD
# ==================================================

section_label("Overview")

col1, col2, col3 = st.columns(3)
col1.metric("Indexed Chunks", indexed_chunks)
col2.metric("Retrieval Method", "Hybrid RAG")
col3.metric("Chunks per Query", top_k)

st.divider()


# ==================================================
# 13. CHAT
# ==================================================

# Question comes from the chat box or from an example button.
question = st.chat_input("Ask a question about the summit report...")

if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

# Example questions (only on an empty chat)
if not st.session_state.messages and not question:
    section_label("Suggested questions")
    left, right = st.columns(2)
    for index, example in enumerate(EXAMPLE_QUESTIONS):
        with (left if index % 2 == 0 else right):
            st.button(
                example,
                key=f"example_{index}",
                on_click=ask_example,
                args=(example,),
            )

# Previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            display_sources(message.get("sources", []))

# New question
if question and question.strip():
    question = question.strip()

    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the report and generating an answer..."):
                result = generate_answer(query=question, retriever=retriever)

            answer, sources = parse_result(result)

            if not answer.strip():
                answer = "I could not find an answer to that in the report."

            st.markdown(answer)
            display_sources(sources)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )

        except Exception as error:
            logger.exception("Answer generation failed.")
            st.error("Something went wrong while generating the answer.")
            with st.expander("Technical details"):
                st.code(str(error))