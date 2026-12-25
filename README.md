# Health Buddy

Health Buddy is a Streamlit health and wellness chatbot. It answers general questions using a Groq language model and retrieved health references. It includes a simple chat interface, suggested starter questions, per-user chat history, and remembered user facts.

> Health Buddy does not provide medical advice and is not a substitute for a healthcare professional. Its responses can be incomplete or incorrect. For emergencies, contact local emergency services.

## Features

- Chat with adjustable short, medium, or long answers.
- Start with suggested questions about sleep, hydration, BMI, exercise, nutrition, and stress.
- Retrieve context from local Markdown documents in `docs/` using ChromaDB and sentence-transformer embeddings.
- Fall back to MedlinePlus and PubMed, then allowlisted health authority web search when local retrieval has no matching results.
- Detect emergency terms and show a configured urgent response.
- Save chat history and user facts in local SQLite storage; delete individual facts or clear a user's data from the sidebar.
- Edit the latest user message and regenerate the latest assistant response.

## Requirements

- Python 3.10 or newer recommended.
- A Groq API key for generated responses.
- `NCBI_API_KEY` and `NCBI_EMAIL` for PubMed retrieval. MedlinePlus does not require credentials.
- Internet access for model calls and external source fallback.

## Setup

1. Create and activate a virtual environment.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies.

   ```powershell
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root:

   ```env
   GROQ_API_KEY=your_groq_api_key
   NCBI_API_KEY=your_ncbi_api_key
   NCBI_EMAIL=you@example.com
   ```

   `API` is also accepted as an alternative environment variable for the Groq key. Do not commit `.env` or real credentials.

4. Run the app.

   ```powershell
   streamlit run app.py
   ```

## Local knowledge base

Put source documents as Markdown files under `docs/`. Optional YAML front matter supports `title`, `url` or `source_url`, `source` or `source_name`, `publisher`, and `attribution`. Then build or refresh the local ChromaDB collection:

```powershell
python ingest.py
```

The ingestion script replaces the `health_docs` collection with chunks from the Markdown files it finds. If `docs/` has no Markdown files, it clears that collection. ChromaDB data is stored in `chroma_db/`.

## Project layout

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface and chat interactions |
| `backend.py` | Response generation, retrieval orchestration, emergency handling, and fact extraction |
| `rag.py` | Queries the local ChromaDB collection |
| `ingest.py` | Reads and embeds Markdown knowledge-base files |
| `ddg_fallback.py` | Allowlisted DuckDuckGo fallback search |
| `ocr.py` | MedlinePlus and PubMed search helpers |
| `memory.py` | SQLite chat and fact storage |
| `prompt.py` | Loads runtime instructions from `Skill.md` and formats prompts |
| `config.py` | Retrieval settings, source allowlist, and emergency contact configuration |
| `logo.png` | App icon and header logo |

## Data and privacy

Chat messages and remembered facts are stored in `memory.db` in the project directory. Local vector data is stored in `chroma_db/`. Both are excluded from Git by `.gitignore`. The app sends questions and relevant conversation context to Groq for response generation; retrieval may also make requests to NCBI/MedlinePlus or DuckDuckGo. Avoid entering information you do not want sent to these services.

## Tests

Test notes and cases are in `tests/test_cases.md`.
