# DocuSense | Document Q&A

DocuSense is a small retrieval-augmented generation (RAG) app. Upload a handbook or research paper, ask a question, then open the cited passage to check the answer.

## Run on Windows

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open PowerShell in the project directory. The separate app environment preserves the existing notebook environment on a development machine.

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-app"
uv sync --locked
uv run --locked streamlit run app.py
```

Open the local URL printed by Streamlit. Set `GROQ_API_KEY` in a local `.env` file or in Streamlit secrets. The checked-in `.env.example` shows the variable name. An existing configured key is sufficient. The first indexing request downloads the MiniLM model, approximately 80 MB. Later requests use the model cache. Development was tested on Windows x64 with Python 3.14.6.

## Try it in two minutes

1. Click **Load demo library** and ask **How long can I borrow a book?** The synthetic handbook gives a fourteen-day loan period.
2. Open **Read supporting passages** and compare the answer with the excerpt.
3. Click **Explain further**, then ask **What is the distance between Mars and Venus?** The second question should receive an insufficient-evidence response.
4. Upload a revised document with the same name. Click **Index selected files**. Use **Remove from library** to discard an indexed document. Both actions clear earlier answers that could cite old text.

## Features

- Multi-file ingestion for PDF, TXT, DOCX, CSV, XLSX, JSON and JSONL. Local development also offers **Sync local data folder** to reconcile additions, edits and removals in `data/`.
- SHA-256 content checks skip duplicate uploads. A replacement is searchable only after every new batch has been indexed.
- Local CPU embeddings, cosine search and up to three evidence passages per question.
- Line-by-line streaming with numbered citations, physical PDF pages starting at one, spreadsheet sheet and row references, and expandable evidence.
- Browser-session libraries and up to twenty chat turns. A simple follow-up resolver carries the topic into short continuation questions.
- Unrelated queries below the retrieval cutoff receive a local refusal. The generation prompt asks Groq to abstain when a retrieved passage lacks the answer.

## Architecture

```mermaid
flowchart LR
    A[Uploads or demo files] --> B[Parse with source locations]
    B --> C[Split within each source location]
    C --> D[Local MiniLM embeddings]
    D --> E[(Session Chroma collection)]
    Q[Question and optional previous topic] --> F[Embed question and search]
    E --> F
    F -->|Below cutoff| R[Insufficient evidence]
    F -->|Matching passages| G[Groq GPT-OSS-20B]
    G --> H[Validate citation numbers and stream lines]
    H --> I[Answer and source excerpts]
```

## Test and evaluate

Run these after setting the environment variable in the setup instructions.

```powershell
uv run --locked python -m unittest discover -s tests -v
uv run --locked python evaluation/evaluate.py
```

The tests use real Chroma and controlled embeddings and model responses. The evaluator uses real MiniLM vectors and compares 20 combinations on nine evidence questions and four unrelated questions. At 320 characters, zero overlap and a 0.32 cutoff, the expected passage ranked first on 9/9 and all 4 unrelated queries were rejected. The old 150/30 split at 0.20 scored 4/9 at rank one and rejected 2/4. These are tuning-set counts on three short synthetic documents. Generalization to longer papers needs a separate test set.

An optional live check runs the demo through Streamlit and makes a request with your configured Groq account. Run `uv run --locked python evaluation/live_smoke.py` when you intend to use API quota.

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that owns the project. Authorize access to the app repository.
2. Choose **Create app**, the repository, branch `main`, and entry point `app.py`.
3. In **Advanced settings**, select Python 3.14 if available or 3.12 within the supported range. Set `GROQ_API_KEY = "your-key"` in **Secrets** using the platform's secure editor. Use an account on Groq's free plan to keep the demo free.
4. Deploy. Community Cloud recognizes `uv.lock` for Python dependency installation. Load the demo and verify the loan-period question and its source. The first model download needs outbound network access.
5. Open the resulting app URL in a separate browser session and confirm its library starts empty.

The repository excludes local credentials, original documents, learning notebooks, model environments, checkpoints and generated indexes. The deployable dataset consists only of the three synthetic example files. A public demo uses the owner's Groq quota. A session ending or the host restarting clears uploads and chat. Questions and selected excerpts go to Groq when an answer is requested. The app accepts up to 12 files per session, 10 MB per file and 600 passages per file. Scanned PDFs require OCR before upload.

## Implementation notes

Direct readers replace the application’s `langchain-community` loaders. The app keeps LangChain's document type, recursive splitter and Groq integration. Chroma’s ONNX implementation runs the same 384-dimensional all-MiniLM-L6-v2 locally and removes the app's PyTorch requirement. Unused FAISS, PyMuPDF, the LangChain umbrella package and notebook-only dependencies were removed from the app lockfile. The original learning notebooks can still use their original environment.

See [the project guide](PROJECT_GUIDE.md) for the module walkthrough, interview answers and resume bullets. Implementation references include [Chroma embeddings](https://docs.trychroma.com/docs/embeddings/embedding-functions), [Chroma distance configuration](https://docs.trychroma.com/docs/collections/configure), [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [LangChain splitter](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter), [LangChain Groq](https://docs.langchain.com/oss/python/integrations/chat/groq), [Groq model listing](https://console.groq.com/docs/model/openai/gpt-oss-20b), [Groq reasoning parameters](https://console.groq.com/docs/reasoning), [pypdf text extraction](https://pypdf.readthedocs.io/en/stable/user/extract-text.html), [Streamlit Cloud dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) and [Cloud secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).
