"""Evaluate NexaCore retrieval using document-level precision and recall at k."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from embedding_model import encode_queries, load_embedding_model
from retriever import DEFAULT_EMBEDDINGS, VectorRetriever

WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = (
    WORKSPACE_ROOT / "nexacore_dataset" / "evaluation" / "questions_grounded.json"
)
DEFAULT_OUTPUT = (
    WORKSPACE_ROOT
    / "nexacore_dataset"
    / "evaluation"
    / "retrieval_metrics_grounded.json"
)


def calculate_metrics(
    retrieved_ids: list[str],
    expected_ids: set[str],
    top_k: int,
) -> dict[str, float]:
    hits = len(set(retrieved_ids[:top_k]) & expected_ids)
    precision = hits / top_k
    recall = hits / len(expected_ids) if expected_ids else 0.0
    return {"precision_at_k": precision, "recall_at_k": recall}


def evaluate(
    retriever: VectorRetriever,
    questions: list[dict[str, Any]],
    query_embeddings: list[Any],
    top_k: int,
    method: str,
    apply_metadata_filters: bool = True,
    use_query_routing: bool = True,
) -> dict[str, Any]:
    if len(questions) != len(query_embeddings):
        raise ValueError("Each evaluation question must have one query embedding")

    all_document_ids = {
        record["document_id"] for record in retriever.records
    }
    per_question: list[dict[str, Any]] = []
    metric_groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    skipped: list[dict[str, Any]] = []
    seen_question_ids: set[str] = set()

    for question, query_embedding in zip(questions, query_embeddings):
        question_id = question.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise ValueError("Every evaluation question must have a question_id")
        if question_id in seen_question_ids:
            raise ValueError(f"Duplicate question_id: {question_id}")
        seen_question_ids.add(question_id)

        expected_ids = question.get("expected_document_ids")
        if not isinstance(expected_ids, list) or not expected_ids:
            raise ValueError(f"{question_id} must have non-empty expected_document_ids")
        unknown_ids = set(expected_ids) - all_document_ids
        if unknown_ids:
            raise ValueError(
                f"{question_id} references unknown documents: {sorted(unknown_ids)}"
            )

        filters = question.get("required_metadata_filters", []) if apply_metadata_filters else []
        if not isinstance(filters, list):
            raise ValueError(f"{question_id} required_metadata_filters must be a list")
        eligible_ids = retriever.matching_document_ids(filters)
        if not set(expected_ids).issubset(eligible_ids):
            skipped.append(
                {
                    "question_id": question_id,
                    "reason": "expected documents do not satisfy required metadata filters",
                    "expected_document_ids": expected_ids,
                    "ineligible_expected_document_ids": sorted(
                        set(expected_ids) - eligible_ids
                    ),
                    "required_metadata_filters": filters,
                }
            )
            continue

        results = retriever.search(
            query_embedding,
            top_k=top_k,
            filters=filters,
            query_text=question["question"],
            method=method,
            use_query_routing=use_query_routing,
        )
        retrieved_ids = [result.document_id for result in results]
        metrics = calculate_metrics(retrieved_ids, set(expected_ids), top_k)
        metric_groups[str(question.get("retrieval_type", "unknown"))].append(metrics)
        per_question.append(
            {
                "question_id": question_id,
                "question": question["question"],
                "retrieval_type": question.get("retrieval_type", "unknown"),
                "expected_document_ids": expected_ids,
                "retrieved_document_ids": retrieved_ids,
                **metrics,
            }
        )

    def average(items: list[dict[str, float]], key: str) -> float:
        return sum(item[key] for item in items) / len(items) if items else 0.0

    evaluated_metrics = [
        metric for group in metric_groups.values() for metric in group
    ]
    return {
        "model": retriever.model_name,
        "retrieval_method": method,
        "top_k": top_k,
        "metadata_filters_applied": apply_metadata_filters,
        "query_intent_routing": use_query_routing,
        "metric_definition": {
            "precision_at_k": "relevant retrieved documents divided by k",
            "recall_at_k": "relevant retrieved documents divided by relevant gold documents",
            "unit": "unique documents; chunk hits are deduplicated",
            "aggregation": "macro average over valid questions",
        },
        "question_count": len(questions),
        "evaluated_question_count": len(per_question),
        "skipped_question_count": len(skipped),
        "precision_at_k": average(evaluated_metrics, "precision_at_k"),
        "recall_at_k": average(evaluated_metrics, "recall_at_k"),
        "by_retrieval_type": {
            retrieval_type: {
                "question_count": len(metrics),
                "precision_at_k": average(metrics, "precision_at_k"),
                "recall_at_k": average(metrics, "recall_at_k"),
            }
            for retrieval_type, metrics in sorted(metric_groups.items())
        },
        "skipped_questions": skipped,
        "per_question": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the local NexaCore retriever with precision@k and recall@k."
    )
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    if args.top_k <= 0:
        raise ValueError("--top-k must be greater than zero")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")

    with args.questions.open(encoding="utf-8") as questions_file:
        questions = json.load(questions_file)
    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation questions file must contain a non-empty JSON list")
    query_texts = [question["question"] for question in questions]

    retriever = VectorRetriever(args.embeddings)
    model = load_embedding_model(
        device=args.device,
        local_files_only=args.local_files_only,
    )
    query_embeddings = encode_queries(
        model,
        query_texts,
        batch_size=args.batch_size,
        model_name=retriever.model_name,
    )
    k_values = sorted({1, min(3, args.top_k), args.top_k})
    evaluations: dict[str, Any] = {}
    for mode, apply_filters, route_queries in (
        ("metadata_filtered", True, True),
        ("unfiltered_routed", False, True),
        ("unfiltered_raw", False, False),
    ):
        evaluations[mode] = {}
        for k in k_values:
            reports = {
                method: evaluate(
                    retriever,
                    questions,
                    query_embeddings,
                    k,
                    method,
                    apply_metadata_filters=apply_filters,
                    use_query_routing=route_queries,
                )
                for method in ("dense", "keyword", "hybrid")
            }
            evaluations[mode][str(k)] = {
                "best_by_precision_at_k": max(
                    reports,
                    key=lambda method: reports[method]["precision_at_k"],
                ),
                "best_by_recall_at_k": max(
                    reports,
                    key=lambda method: reports[method]["recall_at_k"],
                ),
                "methods": reports,
            }
    report = {
        "question_set": str(args.questions),
        "model": retriever.model_name,
        "question_count": len(questions),
        "evaluations": evaluations,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for mode, mode_reports in evaluations.items():
        for k, benchmark in mode_reports.items():
            print(f"{mode.replace('_', ' ').title()} at k={k}:")
            for method, method_report in benchmark["methods"].items():
                print(
                    f"  {method.capitalize()} P@{k}: "
                    f"{method_report['precision_at_k']:.4f}; "
                    f"R@{k}: {method_report['recall_at_k']:.4f}; "
                    f"valid={method_report['evaluated_question_count']}; "
                    f"skipped={method_report['skipped_question_count']}"
                )
    print(f"Detailed report: {args.output}")


if __name__ == "__main__":
    main()
