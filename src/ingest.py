"""PDF ingestion: load, fixed-size chunk, embed, and persist a FAISS index."""
import logging
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import settings, validate_settings

logger = logging.getLogger(__name__)


def build_index(pdf_path: str | Path | None = None) -> int:
    validate_settings()
    source = Path(pdf_path) if pdf_path else settings.data_dir / "Invest Telangana Global Summit 2026 Report.pdf"
    if not source.is_file():
        raise FileNotFoundError(f"Reference PDF not found: {source}. Place it in the data/ folder.")
    if source.suffix.lower() != ".pdf":
        raise ValueError("Only PDF input is supported.")
    pages = PyPDFLoader(str(source)).load()
    if not pages:
        raise ValueError("The PDF contains no readable pages.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = [d for d in splitter.split_documents(pages) if d.page_content.strip()]
    if not chunks:
        raise ValueError("No text chunks were extracted. The PDF may be scanned or empty.")
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )
    index = FAISS.from_documents(chunks, embeddings)
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    index.save_local(str(settings.storage_dir / "faiss_index"))
    logger.info("Indexed %d chunks from %s", len(chunks), source.name)
    return len(chunks)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(f"Successfully indexed {build_index()} chunks.")
