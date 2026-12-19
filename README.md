# Invest Telangana Global Summit 2026 – Hybrid RAG Assistant

## About the Project

I built this project to make it easier to find information from the Invest Telangana Global Summit 2026 report.

Instead of manually reading the entire PDF, users can ask questions through a Streamlit application and receive answers based on the report.

The application uses a Hybrid Retrieval-Augmented Generation (RAG) approach. It combines keyword-based search and semantic search to find relevant information before sending the retrieved context to Google Gemini for answer generation.

## What I Implemented

- PDF loading and text extraction.
- Fixed-size text chunking with overlapping content.
- Google Gemini embeddings for converting text into vectors.
- FAISS for semantic similarity search.
- BM25 for keyword-based retrieval.
- Reciprocal Rank Fusion (RRF) to combine retrieval results.
- Google Gemini for generating answers using retrieved document content.
- Streamlit interface for asking questions and viewing answers.
- Source information to help users identify the retrieved PDF content.

## How the Project Works

The project has two main stages.

### 1. Document Ingestion

First, I load the Invest Telangana Global Summit 2026 PDF and extract its text.

The extracted content is divided into fixed-size chunks with overlap. These chunks are converted into embeddings using Google's Gemini embedding model and stored in a FAISS index.

I also save the chunks and their metadata in JSON format so they can be reused during retrieval.

### 2. Question Answering

When a user asks a question:

1. The question is processed for retrieval.
2. BM25 finds relevant text chunks using keyword matching.
3. FAISS finds semantically similar chunks.
4. Reciprocal Rank Fusion combines the two retrieval rankings.
5. The selected context is passed to Google Gemini.
6. Gemini generates an answer based on the retrieved report content.
7. The application displays the answer along with source information.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| Streamlit | User interface |
| LangChain | RAG pipeline integration |
| Google Gemini | Answer generation |
| Google Gemini Embeddings | Text embeddings |
| FAISS | Vector similarity search |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Combining retrieval results |
| PyPDF | PDF text extraction |
| python-dotenv | Environment variable management |
| pytest | Automated testing |

## Project Structure

```text
HYBRID_RAG_INVESTMENT/
│
├── data/
│   └── Invest Telangana Global Summit 2026 Report.pdf
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── retrieval.py
│   └── qa.py
│
├── storage/
│   ├── .gitkeep
│   └── faiss_index/
│       ├── index.faiss
│       └── index.pkl
│
├── tests/
│   └── test_retrieval_utils.py
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*Note: The `storage` files are generated when document ingestion is completed. The PDF must be placed in the `data` folder.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/PolisettyVARSHINI-123/HYBRID_RAG_INVESTMENT.git
cd HYBRID_RAG_INVESTMENT
```

### 2. Create a Virtual Environment

```bash
py -3.12 -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Open the `.env` file and add your Google API key:

```env
GOOGLE_API_KEY=your_google_api_key
```

Keep your API key private. Never upload your actual `.env` file to GitHub.

### 5. Add the PDF Report

Place the reference PDF inside the `data` folder using this filename:

```text
data/Invest Telangana Global Summit 2026 Report.pdf
```

### 6. Run Document Ingestion

Run the ingestion pipeline:

```bash
python -m src.ingest
```

This process extracts the PDF content, creates text chunks, generates embeddings, and saves the FAISS index and chunk metadata.

Run ingestion before starting the application if the index has not already been created.

### 7. Start the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

**Local URL:**

http://localhost:8501

## Testing

I added automated tests for retrieval utility functions.

To run the tests:

```bash
python -m pytest -v

Test results depend on the test suite and environment. I will update this section with the verified test count and coverage after running the tests.

## Security and Error Handling

I followed basic security and error-handling practices:

- API credentials are loaded through environment variables.
- The API key is not displayed in the Streamlit interface.
- Sensitive environment files are excluded from version control.
- Project paths are managed using Python path utilities.
- Input validation is included in the relevant modules.
- Error handling is included for document loading and question processing.

## What I Learned

While developing this project, I gained practical experience with document processing, text chunking, embeddings, vector databases, keyword retrieval, and hybrid search.

I also learned how Reciprocal Rank Fusion combines different retrieval approaches and how to integrate a RAG pipeline with a Streamlit application.

This project helped me understand how to build a document-based question-answering system using Python and Generative AI technologies.

## Future Improvements

- Support for multiple PDF documents.
- Improved retrieval accuracy.
- Better source highlighting and citations.
- More advanced evaluation of generated answers.
- Support for additional document formats.

---

## Author

**Varshini Polisetty**

**Project:** Invest Telangana Global Summit 2026 – Hybrid RAG Assistant

**Developed using:** Python, LangChain, Google Gemini, FAISS, BM25, and Streamlit.