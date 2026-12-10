# Explaining DocuSense in an interview

“I built a document assistant that retrieves passages before asking a language model to answer. Each citation opens the exact text sent to the model. I tested what happens when a file changes, when the answer is missing, and when a user asks a follow-up.”

## Trace a question

Load the demo library and ask “How long can I borrow a book?” The parser reads the handbook into text sections. The splitter breaks sections into smaller pieces. MiniLM represents each piece as a vector with 384 numbers. Chroma compares the question vector with the stored vectors. The loans passage describes fourteen days. Groq receives the question and the selected text and can answer with a reference such as `[1]`. The interface maps that number back to the passage and filename for that turn.

## Modules and important functions

| File | Responsibilities and design choices |
| --- | --- |
| `app.py` | Draws the sidebar and conversation, reads the key on the server, and keeps each user's store and history in Streamlit session state. `index` reports individual upload results. `queue_question` consumes each submission once. `show_evidence` displays the exact passages cited in an answer. |
| `data_loader.py` | `load_document` takes a name and bytes. It extracts PDF pages separately with pypdf, paragraphs of text from DOCX, records from CSV or JSONL, rows from workbook sheets, and text from TXT or JSON. Each LangChain Document contains text and metadata. `split_documents` splits each document independently so a PDF passage cannot straddle pages. |
| `embeddings.py` | `create_encoder` constructs the ONNX CPU MiniLM encoder. Streamlit caches the resource across users. The index and conversations belong to a single session. |
| `vector_store.py` | `VectorStore` creates a randomly named Chroma collection. `Entry` stores the current fingerprint and passage count. `put` checks hashes before embedding, stages chunks with deterministic IDs, then switches the active version and deletes the previous records. `remove` deletes the corresponding vectors. |
| `retriever.py` | `resolve_question` recognizes short follow-ups such as “Explain further” and includes the previous topic in the search. `retrieve` searches active versions and converts cosine distance to similarity using `1 - distance`. It keeps at most three results above the cutoff. |
| `rag_pipeline.py` | `create_llm` configures the Groq model, request timeout and retry limit. `answer_lines` numbers the passages, streams the response, buffers a line until its citation IDs can be checked, and drops lines with missing or out-of-range IDs. `location` formats the filename and available page, sheet or row. |
| `__init__.py` | Identifies the importable package. The user-facing entry point is the Streamlit app. |
| `tests/test_project.py` | Exercises parsers, source locations, management, isolation, failed replacements, retrieval, abstention, streaming and Streamlit interaction without API charges. |
| `evaluation/` | `questions.json` pairs each query with its expected source and answer phrase. An unrelated question uses null labels. `evaluate.py` computes cosine scores against the example chunks for every configuration. `live_smoke.py` checks an actual demo answer and citation with Groq. |

The project metadata declares compatible package ranges. The lockfile records the specific resolved versions. The Streamlit configuration sets the upload size and color theme. The three synthetic files in `examples/` supply the demo and evaluation corpus. For local folder sync, place your own documents in the optional, Git-ignored `data/` directory.

## Interview questions

**Why use RAG?** A model can generate plausible text from memory. Retrieval supplies the current document passages at question time. Replacing a handbook updates the evidence without training a model.

**What does cosine similarity measure?** It measures the angle between two vectors. Similar meanings often point in similar directions. Here a smaller cosine distance means a closer match. The threshold is a tested retrieval setting, not a probability of correctness.

**How did you choose chunk size and overlap?** I compared passage length, overlap and rejection threshold on labeled queries using the real encoder. The old short chunks sometimes separated a loan rule from its context. With 320 characters, the top passage contained the expected answer on all nine demo questions. Adding 48 characters of overlap gave the same score on this corpus, so I selected zero overlap. A larger corpus could favor different settings.

**How do you handle updates?** I hash the uploaded bytes. Identical content skips embedding. A changed file gets new IDs. Only after the replacement has been indexed does its fingerprint become active. If embedding fails partway, the previous version stays searchable. Removing an upload also clears chat history to prevent stale citations. Syncing the local data folder checks for files removed from disk.

**Why Chroma and ONNX MiniLM?** Chroma already supports cosine search and supplies a CPU runtime for this small model. Together they avoid running a separate database service or downloading a large GPU stack.

**What happens on a follow-up?** A short recognized continuation reuses the last question's topic, retrieves fresh evidence, then generates an answer. An unrelated new question searches independently. More complicated references across several turns can require the user to restate the topic.

**Can the app still hallucinate?** Yes. A valid citation number proves that the passage exists. The model can still misread it, and a related passage can pass the similarity threshold without containing the answer. The interface exposes the excerpt for inspection. In a stronger evaluation I would grade factual support and abstention on unseen, near-topic questions separately.

**Why keep session data in memory?** It gives different visitors separate libraries without accounts or a hosted database. It costs memory and documents must be reloaded after a session ends. Larger multi-user deployments would need quotas, persistent storage and access controls.

**How do you protect secrets and private files?** The app reads the local environment or hosting secrets on the server. Git excludes private material. Parsing and embedding happen on the host, while answer generation sends the question and retrieved text to Groq. I disclose that boundary in the sidebar.

**What would you improve next?** Evaluate on unseen multipage documents, include near-miss questions, and record citation correctness and latency before choosing another retrieval technique.

## Resume bullets

- Built a Streamlit RAG assistant for seven document formats using Chroma, local MiniLM embeddings and Groq, with streamed answers and passage-level citations.
- Implemented SHA-256 duplicate detection, staged document replacement and session-isolated retrieval, with automated tests for stale records and failed updates.
- Evaluated 20 retrieval configurations on 13 labeled demo questions, improving first-ranked evidence hits from 4/9 to 9/9 on the tuning set while rejecting all four unrelated questions.

## Demo checklist

Start with the loan question. Open its source. Upload a text-based PDF of your choice to demonstrate physical page numbering. Replace a file and ask about the new text. Finish with an unrelated question. Explain the small evaluation set and show the test command in the README if asked how you verified the result.
