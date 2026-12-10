import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from embedding_model import DEFAULT_MODEL_NAME
from embed_documents import load_reference_documents
from evaluate_retriever import calculate_metrics, evaluate
from retriever import (
    VectorRetriever,
    parse_metadata_filters,
    preferred_document_type,
    preferred_entity_type,
    policy_version_rank,
)


class RetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.embeddings_path = Path(self.temporary_directory.name) / "chunks.jsonl"
        records = [
            {
                "chunk_id": "DOC-1::chunk-1",
                "document_id": "DOC-1",
                "text": "IT-INC-0042 PostgreSQL database alert",
                "metadata": {
                    "document_id": "DOC-1",
                    "department": "IT",
                    "created_at": "2025-03-01",
                    "confidentiality": "restricted",
                },
                "embedding_model": DEFAULT_MODEL_NAME,
                "embedding": [1.0, 0.0],
            },
            {
                "chunk_id": "DOC-1::chunk-2",
                "document_id": "DOC-1",
                "text": "second chunk",
                "metadata": {
                    "document_id": "DOC-1",
                    "department": "IT",
                    "created_at": "2025-03-01",
                    "confidentiality": "restricted",
                },
                "embedding_model": DEFAULT_MODEL_NAME,
                "embedding": [0.8, 0.2],
            },
            {
                "chunk_id": "DOC-2::chunk-1",
                "document_id": "DOC-2",
                "text": "third chunk",
                "metadata": {
                    "document_id": "DOC-2",
                    "department": "Finance",
                    "created_at": "2024-06-01",
                },
                "embedding_model": DEFAULT_MODEL_NAME,
                "embedding": [0.0, 1.0],
            },
        ]
        self.embeddings_path.write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )
        self.retriever = VectorRetriever(self.embeddings_path)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_reference_data_becomes_searchable_authoritative_records(self) -> None:
        references = {
            metadata["document_id"]: (metadata, text)
            for metadata, text in load_reference_documents()
        }
        project, project_text = references["REF-PROJ-PRJ-2025-014"]
        employee, employee_text = references["REF-EMPL-EMP-009"]
        self.assertEqual(project["project_id"], "PRJ-2025-014")
        self.assertIn("MAD 3,200,000", project_text)
        self.assertIn("Hanae Idrissi", employee_text)
        self.assertEqual(employee["employee_id"], "EMP-009")
        self.assertEqual(references["REF-ORG-NEXACORE"][0]["entity_type"], "company")

    def test_search_deduplicates_chunks_and_applies_metadata_filter(self) -> None:
        results = self.retriever.search(
            np.asarray([1.0, 0.0]),
            top_k=5,
            filters=["department=IT"],
            method="dense",
        )
        self.assertEqual([result.document_id for result in results], ["DOC-1"])
        self.assertEqual(results[0].chunk_id, "DOC-1::chunk-1")

    def test_raw_search_preserves_similarity_order_without_intent_routing(self) -> None:
        results = self.retriever.search(
            np.asarray([0.0, 1.0]),
            top_k=1,
            method="dense",
            use_query_routing=False,
        )
        self.assertEqual(results[0].document_id, "DOC-2")

    def test_keyword_search_finds_exact_identifiers(self) -> None:
        results = self.retriever.search(
            None,
            query_text="IT-INC-0042",
            method="keyword",
        )
        self.assertEqual([result.document_id for result in results], ["DOC-1"])

    def test_keyword_is_default_search_method(self) -> None:
        results = self.retriever.search(
            None,
            query_text="IT-INC-0042",
            top_k=1,
        )
        self.assertEqual([result.document_id for result in results], ["DOC-1"])

    def test_keyword_search_includes_searchable_metadata(self) -> None:
        results = self.retriever.search(
            None,
            query_text="restricted",
            method="keyword",
        )
        self.assertEqual([result.document_id for result in results], ["DOC-1"])

    def test_hybrid_fusion_can_promote_exact_identifier_match(self) -> None:
        results = self.retriever.search(
            np.asarray([0.0, 1.0]),
            query_text="IT-INC-0042",
            method="hybrid",
        )
        self.assertEqual(results[0].document_id, "DOC-1")

    def test_date_range_filters_document_creation_date(self) -> None:
        matches = self.retriever.matching_document_ids(["created_at:2024-2025"])
        self.assertEqual(matches, {"DOC-1", "DOC-2"})
        self.assertEqual(
            self.retriever.matching_document_ids(["date:2023"]),
            set(),
        )

    def test_unknown_filter_fails_instead_of_being_ignored(self) -> None:
        with self.assertRaises(ValueError):
            parse_metadata_filters(["made_up_field=value"])

    def test_query_intent_prefers_canonical_project_record(self) -> None:
        filters = parse_metadata_filters(["client_id=CLI-003"])
        self.assertEqual(
            preferred_entity_type("Which project is associated with CLI-003?", filters),
            "project",
        )

    def test_query_intent_prefers_requested_document_type(self) -> None:
        self.assertEqual(preferred_document_type("Which invoice has this ID?", []), "invoice")

    def test_policy_version_intent_ranks_current_and_superseded_records(self) -> None:
        current = {"tags": ["current"]}
        superseded = {"tags": ["superseded"]}
        self.assertLess(policy_version_rank("current hybrid policy", current), policy_version_rank("current hybrid policy", superseded))
        self.assertEqual(
            policy_version_rank("earlier rule replaced by newer policy", current),
            policy_version_rank("earlier rule replaced by newer policy", superseded),
        )

    def test_precision_and_recall_at_k(self) -> None:
        self.assertEqual(
            calculate_metrics(["DOC-1"], {"DOC-1", "DOC-2"}, top_k=2),
            {"precision_at_k": 0.5, "recall_at_k": 0.5},
        )

    def test_evaluator_skips_expected_documents_outside_filter(self) -> None:
        question = {
            "question_id": "Q-1",
            "question": "example?",
            "expected_document_ids": ["DOC-1"],
            "required_metadata_filters": ["department=Finance"],
            "retrieval_type": "keyword",
        }
        report = evaluate(
            self.retriever,
            [question],
            [np.asarray([1.0, 0.0])],
            top_k=1,
            method="dense",
        )
        self.assertEqual(report["evaluated_question_count"], 0)
        self.assertEqual(report["skipped_question_count"], 1)


if __name__ == "__main__":
    unittest.main()
