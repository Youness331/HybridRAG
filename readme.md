#  Hybrid RAG

## Implemented features

- Local document chunking and embedding with `BAAI/bge-small-en-v1.5`.
- Local retrieval using BM25 keyword search (default), dense vector search, or
  hybrid search.
- Metadata filters and query routing for canonical project, employee, client,
  and document records.
- Answer generation through OpenRouter, grounded in retrieved passages and
  returned with document citations.
- OpenRouter configuration through a local `.env` file.
- A 35-question, source-grounded retrieval benchmark.

## Retrieval metrics

Scores below are macro-averaged over the 35-question grounded benchmark.

| Retrieval setup | P@1 | R@1 | P@5 | R@5 |
| --- | ---: | ---: | ---: | ---: |
| Raw BM25 keyword | 0.829 | 0.800 | 0.194 | 0.914 |
| BM25 with query routing | 1.000 | 0.950 | 0.229 | 1.000 |

Query routing uses deterministic entity and document-type hints, so its
results are not a pure embedding-model comparison. The benchmark measures
retrieval, not the accuracy of generated LLM answers.

## Clone and run (Windows PowerShell)

Requirements: Git and Python 3.10 or newer.

```powershell
git clone https://github.com/Youness331/HybridRAG.git
Set-Location .\HybridRAG
py -3.10 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace `your_openrouter_api_key_here` with your OpenRouter
API key. Then run a question:

```powershell
.\venv\Scripts\python.exe .\rag_assistant.py --query "What is the budget for project PRJ-2025-014?"
```

The repository includes the generated local index. To rebuild it after
changing source documents, run:

```powershell
.\venv\Scripts\python.exe .\embed_documents.py
```
