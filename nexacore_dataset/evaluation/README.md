# Retrieval evaluation

`questions_grounded.json` is the current retrieval benchmark. Its 35 questions
are grounded in canonical project, employee, client, company, catalog, or
document records. The original `questions.json` is retained as a legacy set;
its expected document IDs are inconsistent with the generated document
content, so its scores should not be used to compare retrieval models.
The grounded score is a new baseline after adding searchable canonical
reference records and enriching several source documents; it is not an
apples-to-apples model-only comparison with the legacy score.

The benchmark report includes metadata-filtered retrieval, unfiltered retrieval
with query-intent routing, and an unfiltered raw baseline without that routing.
Each reports precision and recall at k=1, 3, and 5. Results are document-level
and deduplicate chunks. For single-source factual questions, P@1/R@1 are the
most interpretable; P@5 is naturally lower when only one document is relevant.
On the current English, identifier-heavy corpus, BM25 keyword retrieval is the
best unfiltered raw baseline; it is the CLI default. Dense and fused hybrid
search remain selectable with `--method dense` or `--method hybrid`.

Rebuild local embeddings and run the benchmark from the repository root:

```powershell
python .\embed_documents.py --local-files-only
python .\evaluate_retriever.py --local-files-only
```

The embedding index includes Markdown documents and searchable records derived
from `reference_data/*.json`. `retrieval_metrics_grounded.json` contains the
per-question rankings and aggregate metrics. The legacy set can still be run
explicitly with `--questions .\nexacore_dataset\evaluation\questions.json`.
