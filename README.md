# DocuSense

[**Open the live application**](https://docusense-ait-pune.streamlit.app/)

DocuSense is a document question-answering app built with retrieval-augmented generation (RAG). Upload files, ask a question, and inspect the passages behind the answer. It is designed for small document collections such as course notes, research papers, and handbooks.

## Try the live demo

1. Open the sidebar and select **Load demo library**.
2. Ask **How long can I borrow a book?** The demo handbook gives a fourteen-day loan period.
3. Expand **Read supporting passages** to verify the citation in `library.txt`.

## Features

- **Multi-file uploads** for PDF, TXT, DOCX, CSV, XLSX, JSON, and JSONL.
- **Document management** with SHA-256 duplicate detection, same-name replacement, and removal. The app indexes a replacement before making it searchable.
- **Streaming answers with citations** that open the supporting excerpts. PDF citations use one-based physical page numbers. Spreadsheet citations include sheet and row.
- **Session-based chat** with separate document libraries, recent conversation history, and an **Explain further** follow-up.
- **Insufficient-evidence handling** that skips the model call when no passage meets the retrieval cutoff.

## Technology stack

| Layer | Technology |
| --- | --- |
| App | Python, Streamlit, Streamlit Community Cloud |
| Parsing | pypdf, docx2txt, openpyxl, Python standard library |
| Chunking and model integration | LangChain Core, LangChain Text Splitters, LangChain Groq |
| Embeddings | all-MiniLM-L6-v2 via ONNX Runtime on CPU, 384 dimensions |
| Vector search | ChromaDB with cosine similarity |
| Answer generation | OpenAI GPT-OSS-20B through Groq |
| Dependency management | uv and `uv.lock` |

## RAG architecture

```mermaid
flowchart LR
    A["Upload or load demo files"] --> B["Parse text and record source locations"]
    B --> C["Split text and embed with MiniLM"]
    C --> D[("Session Chroma collection")]
    Q["Question and optional prior topic"] --> E["Embed question and retrieve passages"]
    D --> E
    E -->|No match above cutoff| R["Insufficient evidence"]
    E -->|Up to three matches| G["Groq GPT-OSS-20B"]
    G --> V["Check citation IDs and stream answer"]
    V --> S["Show cited source excerpts"]
```

Parsing keeps each PDF page separate so chunks retain precise source locations. The app uses 320-character chunks with zero overlap and a cosine similarity cutoff of 0.32. Citation validation checks that each displayed reference points to a retrieved passage. Readers can open the excerpt to check whether it supports the claim.

## Folder structure

```text
docusense/
├── app.py                      # Streamlit entry point
├── src/docusense/
│   ├── data_loader.py          # Parse files and split source text
│   ├── embeddings.py           # Load the CPU embedding model
│   ├── vector_store.py         # Manage Chroma collections and documents
│   ├── retriever.py            # Resolve short follow-ups and search
│   └── rag_pipeline.py         # Generate answers and validate citations
├── examples/                   # Three synthetic demo documents
├── evaluation/                 # Labeled questions and evaluation scripts
├── tests/                      # Automated checks
├── .streamlit/config.toml      # Theme and upload-size limit
├── .env.example                # Empty credential template
├── pyproject.toml              # Package metadata and dependencies
├── uv.lock                     # Resolved dependency versions
└── PROJECT_GUIDE.md            # Code walkthrough and interview preparation
```

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. The project pins Python 3.14 and supports Python 3.12 through 3.14.

```powershell
git clone https://github.com/ht7206141745-maker/docusense.git
cd docusense
$env:UV_PROJECT_ENVIRONMENT = ".venv-app"
uv sync --locked
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in your local `.env` to a key from the [Groq Console](https://console.groq.com/keys). Git ignores `.env`. If you already have a local `.env`, use it and skip the copy step.

```powershell
uv run --locked streamlit run app.py
```

Open the local URL printed by Streamlit. The first indexing request downloads the roughly 80 MB MiniLM model. On macOS or Linux, set the app environment with `export UV_PROJECT_ENVIRONMENT=.venv-app` and use `cp .env.example .env` in place of `Copy-Item`.

## Testing and evaluation

```powershell
uv run --locked python -m unittest discover -s tests -v
uv run --locked python evaluation/evaluate.py
```

The automated tests cover document parsing, page references, duplicate detection, replacement, deletion, session isolation, and the chat flow. The evaluation compares 20 retrieval settings using real MiniLM embeddings. The selected settings put the expected evidence first for **9 of 9** answerable questions and rejected **4 of 4** unrelated questions on the three-document synthetic tuning set.

For an optional end-to-end check using Groq quota, run `uv run --locked python evaluation/live_smoke.py`.

## Deployment and data handling

On Streamlit Community Cloud, deploy the `main` branch with `app.py` as the entry point. The host installs dependencies from `uv.lock`. Configure `GROQ_API_KEY` in **Advanced settings → Secrets** before deploying. [Streamlit Secrets documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

Parsing, embeddings, and retrieval run on the app host. The question and retrieved excerpts go to Groq for answer generation. Uploads and chat history are scoped to the browser session. The included demo documents are synthetic. Each session supports up to 12 documents, with limits of 10 MB and 600 passages per file. Scanned PDFs need OCR before upload.

[Project guide](PROJECT_GUIDE.md)
