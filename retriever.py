"""Metadata-filtered dense retrieval over the local NexaCore chunk vectors."""

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from numpy.typing import NDArray

from embedding_model import DEFAULT_MODEL_NAME, encode_queries, load_embedding_model

WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_EMBEDDINGS = WORKSPACE_ROOT / "nexacore_dataset" / "embeddings" / "chunks.jsonl"
SUPPORTED_METADATA_FIELDS = {
    "document_id",
    "title",
    "department",
    "document_type",
    "project_id",
    "client_id",
    "author",
    "created_at",
    "updated_at",
    "confidentiality",
    "tags",
    "related_documents",
    "entity_type",
    "employee_id",
}
YEAR_RANGE_PATTERN = re.compile(r"^(\d{4})-(\d{4})$")
YEAR_PATTERN = re.compile(r"^\d{4}$")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", re.IGNORECASE)
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60


@dataclass(frozen=True)
class SearchResult:
    document_id: str
    chunk_id: str
    score: float
    text: str
    metadata: dict[str, Any]


def parse_metadata_filters(filters: Iterable[str]) -> list[tuple[str, Any]]:
    """Parse exact field=value filters and created_at year/range filters."""
    parsed: list[tuple[str, Any]] = []
    for filter_expression in filters:
        if "=" in filter_expression:
            field, value = filter_expression.split("=", 1)
            field = field.strip()
            value = value.strip()
            if field not in SUPPORTED_METADATA_FIELDS:
                raise ValueError(f"Unsupported metadata filter field: {field}")
            parsed.append((field, None if value.lower() == "null" else value))
            continue

        if ":" not in filter_expression:
            raise ValueError(f"Invalid metadata filter: {filter_expression}")

        field, value = filter_expression.split(":", 1)
        field = field.strip()
        value = value.strip()
        if field == "date":
            field = "created_at"
        if field != "created_at":
            raise ValueError(f"Unsupported metadata filter: {filter_expression}")

        year_range = YEAR_RANGE_PATTERN.fullmatch(value)
        if year_range:
            first_year, last_year = map(int, year_range.groups())
            if first_year > last_year:
                raise ValueError(f"Invalid date range: {filter_expression}")
            parsed.append((field, (f"{first_year:04d}-01-01", f"{last_year:04d}-12-31")))
        elif YEAR_PATTERN.fullmatch(value):
            parsed.append((field, (f"{value}-01-01", f"{value}-12-31")))
        else:
            raise ValueError(f"Invalid date filter: {filter_expression}")
    return parsed


def matches_filters(metadata: dict[str, Any], filters: Iterable[tuple[str, Any]]) -> bool:
    for field, expected in filters:
        actual = metadata.get(field)
        if field in {"created_at", "updated_at"} and isinstance(expected, tuple):
            actual_date = str(actual)
            if not expected[0] <= actual_date <= expected[1]:
                return False
        elif isinstance(actual, list):
            if expected not in actual:
                return False
        elif actual != expected:
            return False
    return True


def preferred_entity_type(
    query_text: str,
    filters: Iterable[tuple[str, Any]],
    project_names: Iterable[str] = (),
) -> str | None:
    """Prefer canonical reference records when query intent identifies an entity."""
    filter_map = dict(filters)
    if filter_map.get("entity_type") is not None:
        return str(filter_map["entity_type"])
    if filter_map.get("project_id") is not None:
        return "project"
    if filter_map.get("employee_id") is not None:
        return "employee"
    if filter_map.get("client_id") is not None:
        return "project" if re.search(r"\bproject\b", query_text, re.IGNORECASE) else "client"
    if re.search(r"\bno (?:external )?client\b|\bwithout a client\b", query_text, re.IGNORECASE):
        return "project"
    if re.search(r"\bPRJ-\d{4}-\d+\b", query_text, re.IGNORECASE):
        return "project"
    if re.search(r"\bEMP-\d+\b", query_text, re.IGNORECASE):
        return "employee"
    if re.search(r"\bCLI-\d+\b", query_text, re.IGNORECASE):
        return "project" if re.search(r"\bproject\b", query_text, re.IGNORECASE) else "client"
    if re.search(r"\b(headquartered|headquarters)\b", query_text, re.IGNORECASE):
        return "company"
    if re.search(
        r"\b(source of truth|source is authoritative|dataset|date range)\b"
        r"|\bformat\b.*\b(document|employee) (?:ids?|identifiers?)\b"
        r"|\b(document|employee) (?:ids?|identifiers?)\b.*\bformat(?:ted)?\b",
        query_text,
        re.IGNORECASE,
    ):
        return "dataset_catalog"
    if any(
        re.search(re.escape(name), query_text, re.IGNORECASE)
        for name in project_names
        if name
    ):
        return "project"
    if re.search(
        r"\b(employee|who manages|who is the (?:cto|ceo)|chief technology officer|job title|employee id|"
        r"leads the people|people department)\b",
        query_text,
        re.IGNORECASE,
    ):
        return "employee"
    if re.search(
        r"\b(project|budget|funding|technology|technologies|tech stack|"
        r"platform|project status)\b",
        query_text,
        re.IGNORECASE,
    ):
        return "project"
    return None


def preferred_document_type(
    query_text: str,
    filters: Iterable[tuple[str, Any]],
) -> str | None:
    """Promote a document type explicitly requested by the query."""
    filtered_type = dict(filters).get("document_type")
    if isinstance(filtered_type, str):
        return filtered_type
    type_terms = (
        (r"\binvoices?\b", "invoice"),
        (r"\bincidents?\b", "incident_report"),
        (r"\bpolicies\b|\bpolicy\b", "policy"),
        (r"\bmeeting minutes\b|\bminutes\b", "meeting_minutes"),
        (r"\bcontracts?\b", "contract"),
        (r"\bproposals?\b", "proposal"),
        (r"\bprocedures?\b", "procedure"),
    )
    for pattern, document_type in type_terms:
        if re.search(pattern, query_text, re.IGNORECASE):
            return document_type
    return None


def policy_version_rank(query_text: str, metadata: dict[str, Any]) -> int:
    """Rank the requested current or superseded policy version appropriately."""
    tags = {str(tag).lower() for tag in metadata.get("tags", [])}
    asks_for_current = bool(
        re.search(r"\b(current|newer|updated|latest)\b", query_text, re.IGNORECASE)
    )
    asks_for_old = bool(
        re.search(r"\b(earlier|older|old|previous|superseded)\b", query_text, re.IGNORECASE)
    )

    if asks_for_current and asks_for_old:
        return 0 if {"current", "superseded"} & tags else 1
    if asks_for_current:
        return 0 if "current" in tags else 1
    if asks_for_old:
        return 0 if "superseded" in tags else 1
    return 1


class VectorRetriever:
    """Loads normalized chunk vectors and returns the best chunk per document."""

    def __init__(
        self,
        embeddings_path: Path = DEFAULT_EMBEDDINGS,
        expected_model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        if not embeddings_path.is_file():
            raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")

        records: list[dict[str, Any]] = []
        with embeddings_path.open(encoding="utf-8") as embeddings_file:
            for line_number, line in enumerate(embeddings_file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at {embeddings_path}:{line_number}"
                    ) from error
                if not isinstance(record, dict):
                    raise ValueError(f"Expected a JSON object at line {line_number}")
                records.append(record)

        if not records:
            raise ValueError(f"No embedding records found in {embeddings_path}")

        vectors: list[NDArray[np.float32]] = []
        dimension: int | None = None
        for line_number, record in enumerate(records, start=1):
            model_name = record.get("embedding_model")
            if model_name != expected_model_name:
                raise ValueError(
                    f"Embedding model mismatch at record {line_number}: "
                    f"expected {expected_model_name!r}, got {model_name!r}"
                )
            for required_field in ("chunk_id", "document_id", "text", "metadata", "embedding"):
                if required_field not in record:
                    raise ValueError(
                        f"Embedding record {line_number} is missing {required_field!r}"
                    )

            vector = np.asarray(record["embedding"], dtype=np.float32)
            if vector.ndim != 1 or not np.isfinite(vector).all():
                raise ValueError(f"Invalid embedding vector at record {line_number}")
            if dimension is None:
                dimension = vector.size
            elif vector.size != dimension:
                raise ValueError(f"Inconsistent vector dimension at record {line_number}")
            norm = float(np.linalg.norm(vector))
            if not math.isfinite(norm) or norm == 0:
                raise ValueError(f"Zero or invalid embedding vector at record {line_number}")
            vectors.append(vector / norm)

        self.records = records
        self.vectors = np.vstack(vectors)
        self.model_name = expected_model_name
        self.tokens = [
            self._tokenize(
                " ".join(
                    [
                        str(record["text"]),
                        str(record["metadata"].get("title", "")),
                        str(record["document_id"]),
                        " ".join(
                            str(value)
                            for key, value in record["metadata"].items()
                            if key != "related_documents" and value is not None
                        ),
                    ]
                )
            )
            for record in records
        ]
        self.project_names = [
            str(record["metadata"].get("title", "")).split(" (", 1)[0]
            for record in records
            if record["metadata"].get("entity_type") == "project"
        ]

    def matching_document_ids(self, filters: Iterable[str] = ()) -> set[str]:
        parsed_filters = parse_metadata_filters(filters)
        return {
            record["document_id"]
            for record in self.records
            if matches_filters(record["metadata"], parsed_filters)
        }

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return TOKEN_PATTERN.findall(text.lower())

    def _keyword_scores(self, candidate_indexes: list[int], query_text: str) -> dict[str, SearchResult]:
        query_terms = self._tokenize(query_text)
        if not query_terms or not candidate_indexes:
            return {}

        document_frequency: Counter[str] = Counter()
        document_lengths: dict[int, int] = {}
        for index in candidate_indexes:
            terms = self.tokens[index]
            document_frequency.update(set(terms))
            document_lengths[index] = len(terms)

        average_length = sum(document_lengths.values()) / len(document_lengths)
        if average_length == 0:
            return {}

        best_by_document: dict[str, SearchResult] = {}
        for index in candidate_indexes:
            record = self.records[index]
            term_counts = Counter(self.tokens[index])
            length = document_lengths[index]
            score = 0.0
            for term in query_terms:
                frequency = term_counts.get(term, 0)
                if not frequency:
                    continue
                df = document_frequency[term]
                inverse_document_frequency = math.log(
                    1 + (len(candidate_indexes) - df + 0.5) / (df + 0.5)
                )
                denominator = frequency + BM25_K1 * (
                    1 - BM25_B + BM25_B * length / average_length
                )
                score += inverse_document_frequency * (
                    frequency * (BM25_K1 + 1) / denominator
                )
            if score <= 0:
                continue

            document_id = record["document_id"]
            previous = best_by_document.get(document_id)
            if previous is None or score > previous.score:
                best_by_document[document_id] = SearchResult(
                    document_id=document_id,
                    chunk_id=record["chunk_id"],
                    score=score,
                    text=record["text"],
                    metadata=record["metadata"],
                )
        return best_by_document

    def search(
        self,
        query_embedding: NDArray[np.floating[Any]] | None,
        top_k: int = 5,
        filters: Iterable[str] = (),
        query_text: str | None = None,
        method: str = "keyword",
        use_query_routing: bool = True,
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if method not in {"dense", "keyword", "hybrid"}:
            raise ValueError(f"Unsupported retrieval method: {method}")
        if method in {"keyword", "hybrid"} and query_text is None:
            raise ValueError(f"query_text is required for {method} retrieval")

        parsed_filters = parse_metadata_filters(filters)
        query = query_text or ""
        preferred_type = (
            preferred_entity_type(query, parsed_filters, self.project_names)
            if use_query_routing
            else None
        )
        preferred_doc_type = (
            preferred_document_type(query, parsed_filters)
            if use_query_routing
            else None
        )
        exact_identifiers = (
            re.findall(
                r"\b(?:PRJ-\d{4}-\d+|EMP-\d+|CLI-\d+|INV-\d{4}-\d+|"
                r"IT-INC-\d+|DOC-[A-Z]{3}-\d+)\b",
                query,
                re.IGNORECASE,
            )
            if use_query_routing
            else []
        )
        candidate_indexes = [
            index
            for index, record in enumerate(self.records)
            if matches_filters(record["metadata"], parsed_filters)
            and not (
                use_query_routing
                and re.search(
                    r"\bno (?:external )?client\b|\bwithout a client\b",
                    query,
                    re.IGNORECASE,
                )
                and record["metadata"].get("entity_type") == "project"
                and record["metadata"].get("client_id") is not None
            )
        ]
        dense_best_by_document: dict[str, SearchResult] = {}
        if method != "keyword":
            if query_embedding is None:
                raise ValueError(f"query_embedding is required for {method} retrieval")
            query_vector = np.asarray(query_embedding, dtype=np.float32)
            if query_vector.ndim != 1 or query_vector.size != self.vectors.shape[1]:
                raise ValueError(
                    f"Query vector must have shape ({self.vectors.shape[1]},)"
                )
            if not np.isfinite(query_vector).all():
                raise ValueError("Query vector contains non-finite values")
            query_norm = float(np.linalg.norm(query_vector))
            if query_norm == 0:
                raise ValueError("Query vector must not be zero")
            query_vector /= query_norm

            for index in candidate_indexes:
                record = self.records[index]
                score = float(np.dot(self.vectors[index], query_vector))
                result = SearchResult(
                    document_id=record["document_id"],
                    chunk_id=record["chunk_id"],
                    score=score,
                    text=record["text"],
                    metadata=record["metadata"],
                )
                previous = dense_best_by_document.get(result.document_id)
                if previous is None or result.score > previous.score:
                    dense_best_by_document[result.document_id] = result

        dense_ranked = sorted(
            dense_best_by_document.values(),
            key=lambda result: (
                0
                if any(
                    re.search(re.escape(identifier), result.text, re.IGNORECASE)
                    or re.search(
                        re.escape(identifier),
                        str(result.metadata),
                        re.IGNORECASE,
                    )
                    for identifier in exact_identifiers
                )
                else 1,
                0
                if preferred_type is not None
                and result.metadata.get("entity_type") == preferred_type
                else 1,
                0
                if preferred_doc_type is not None
                and result.metadata.get("document_type") == preferred_doc_type
                else 1,
                policy_version_rank(query, result.metadata)
                if use_query_routing
                else 1,
                -result.score,
                result.document_id,
            ),
        )
        if method == "dense":
            return dense_ranked[:top_k]

        keyword_best_by_document = self._keyword_scores(
            candidate_indexes,
            query_text or "",
        )
        keyword_ranked = sorted(
            keyword_best_by_document.values(),
            key=lambda result: (
                0
                if any(
                    re.search(re.escape(identifier), result.text, re.IGNORECASE)
                    or re.search(
                        re.escape(identifier),
                        str(result.metadata),
                        re.IGNORECASE,
                    )
                    for identifier in exact_identifiers
                )
                else 1,
                0
                if preferred_type is not None
                and result.metadata.get("entity_type") == preferred_type
                else 1,
                0
                if preferred_doc_type is not None
                and result.metadata.get("document_type") == preferred_doc_type
                else 1,
                policy_version_rank(query, result.metadata)
                if use_query_routing
                else 1,
                -result.score,
                result.document_id,
            ),
        )
        if method == "keyword":
            return keyword_ranked[:top_k]

        dense_ranks = {
            result.document_id: rank
            for rank, result in enumerate(dense_ranked, start=1)
        }
        keyword_ranks = {
            result.document_id: rank
            for rank, result in enumerate(keyword_ranked, start=1)
        }
        all_document_ids = set(dense_ranks) | set(keyword_ranks)
        fused_results: list[SearchResult] = []
        for document_id in all_document_ids:
            reciprocal_rank_score = sum(
                1 / (RRF_K + rank)
                for rank in (dense_ranks.get(document_id), keyword_ranks.get(document_id))
                if rank is not None
            )
            best_chunk = (
                keyword_best_by_document[document_id]
                if document_id not in dense_ranks
                or (
                    document_id in keyword_ranks
                    and keyword_ranks[document_id] < dense_ranks[document_id]
                )
                else dense_best_by_document[document_id]
            )
            fused_results.append(
                SearchResult(
                    document_id=document_id,
                    chunk_id=best_chunk.chunk_id,
                    score=reciprocal_rank_score,
                    text=best_chunk.text,
                    metadata=best_chunk.metadata,
                )
            )
        return sorted(
            fused_results,
            key=lambda result: (
                0
                if any(
                    re.search(re.escape(identifier), result.text, re.IGNORECASE)
                    or re.search(
                        re.escape(identifier),
                        str(result.metadata),
                        re.IGNORECASE,
                    )
                    for identifier in exact_identifiers
                )
                else 1,
                0
                if preferred_type is not None
                and result.metadata.get("entity_type") == preferred_type
                else 1,
                0
                if preferred_doc_type is not None
                and result.metadata.get("document_type") == preferred_doc_type
                else 1,
                policy_version_rank(query, result.metadata)
                if use_query_routing
                else 1,
                -result.score,
                result.document_id,
            ),
        )[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the local NexaCore vector index.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--method", choices=("dense", "keyword", "hybrid"), default="keyword")
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        help="Metadata filter, e.g. department=IT or created_at:2024-2026.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    retriever = VectorRetriever(args.embeddings)
    query_vector = None
    if args.method != "keyword":
        model = load_embedding_model(
            device=args.device,
            local_files_only=args.local_files_only,
        )
        query_vector = encode_queries(
            model,
            [args.query],
            model_name=retriever.model_name,
        )[0]
    results = retriever.search(
        query_vector,
        top_k=args.top_k,
        filters=args.filter,
        query_text=args.query,
        method=args.method,
    )
    print(
        json.dumps(
            [
                {
                    "document_id": result.document_id,
                    "chunk_id": result.chunk_id,
                    "score": result.score,
                    "text": result.text,
                    "metadata": result.metadata,
                }
                for result in results
            ],
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
