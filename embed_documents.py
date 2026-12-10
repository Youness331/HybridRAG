import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

from embedding_model import DEFAULT_MODEL_NAME, load_embedding_model

WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_DOCUMENTS_DIR = WORKSPACE_ROOT / "nexacore_dataset" / "documents"
DEFAULT_OUTPUT = WORKSPACE_ROOT / "nexacore_dataset" / "embeddings" / "chunks.jsonl"
REFERENCE_DATA_DIR = WORKSPACE_ROOT / "nexacore_dataset" / "reference_data"
MANIFEST_PATH = WORKSPACE_ROOT / "nexacore_dataset" / "dataset_manifest.json"
REQUIRED_METADATA_FIELDS = {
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
}
REFERENCE_METADATA = {
    "document_type": "technical_documentation",
    "created_at": "2026-01-01",
    "updated_at": "2026-01-01",
    "confidentiality": "internal",
    "related_documents": [],
}


def parse_document(path: Path) -> tuple[dict[str, Any], str]:
    """Read YAML frontmatter and body from one Markdown document."""
    content = path.read_text(encoding="utf-8")
    if not content.startswith("---\n"):
        raise ValueError(f"{path} does not start with YAML frontmatter")

    frontmatter, separator, body = content[4:].partition("\n---\n")
    if not separator:
        raise ValueError(f"{path} has unterminated YAML frontmatter")

    metadata = yaml.safe_load(frontmatter)
    if not isinstance(metadata, dict):
        raise ValueError(f"{path} frontmatter must be a YAML mapping")

    missing = REQUIRED_METADATA_FIELDS.difference(metadata)
    if missing:
        raise ValueError(f"{path} is missing metadata fields: {', '.join(sorted(missing))}")

    document_body = body.strip()
    if not document_body:
        raise ValueError(f"{path} has an empty document body")
    return metadata, document_body


def load_reference_documents() -> list[tuple[dict[str, Any], str]]:
    """Convert authoritative JSON reference data into retrievable records."""
    references: list[tuple[dict[str, Any], str]] = []

    def add_reference(
        document_id: str,
        title: str,
        entity_type: str,
        department: str,
        text: str,
        **metadata_values: Any,
    ) -> None:
        metadata = {
            **REFERENCE_METADATA,
            "document_id": document_id,
            "title": title,
            "department": department,
            "project_id": None,
            "client_id": None,
            "author": "NexaCore Reference Data",
            "tags": ["reference_data", entity_type],
            "entity_type": entity_type,
            **metadata_values,
        }
        references.append((metadata, text))

    for source_file, entity_type, id_field, title_field, render in (
        (
            "employees.json",
            "employee",
            "employee_id",
            "name",
            lambda item: (
                f"Employee profile: {item['name']} ({item['employee_id']}). "
                f"Job title: {item['title']}. Department: {item['department']}."
            ),
        ),
        (
            "projects.json",
            "project",
            "project_id",
            "name",
            lambda item: (
                f"Project profile: {item['name']} ({item['project_id']}). "
                f"Client ID: {item['client_id'] or 'none'}; "
                f"approved budget: MAD {item['budget_mad']:,}; "
                f"status: {item['status']}; "
                f"technology stack: {item['technology']}."
            ),
        ),
        (
            "clients.json",
            "client",
            "client_id",
            "name",
            lambda item: (
                f"Client profile: {item['name']} ({item['client_id']}). "
                f"Sector: {item['sector']}. Country: {item['country']}."
            ),
        ),
    ):
        source_path = REFERENCE_DATA_DIR / source_file
        if not source_path.is_file():
            raise FileNotFoundError(f"Reference data not found: {source_path}")
        items = json.loads(source_path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError(f"{source_path} must contain a JSON list")
        for item in items:
            entity_id = item.get(id_field)
            name = item.get(title_field)
            if not isinstance(entity_id, str) or not isinstance(name, str):
                raise ValueError(f"Invalid {entity_type} record in {source_path}")
            entity_metadata = {id_field: entity_id}
            if entity_type == "project":
                entity_metadata.update(
                    project_id=entity_id,
                    client_id=item.get("client_id"),
                )
            elif entity_type == "client":
                entity_metadata["client_id"] = entity_id
            reference_prefix = {
                "employee": "REF-EMPL",
                "project": "REF-PROJ",
                "client": "REF-CLIE",
            }[entity_type]
            add_reference(
                f"{reference_prefix}-{entity_id}",
                f"{name} ({entity_id})",
                entity_type,
                item.get("department", "Management"),
                render(item),
                **entity_metadata,
            )

    company_path = REFERENCE_DATA_DIR / "company.json"
    if not company_path.is_file():
        raise FileNotFoundError(f"Company reference data not found: {company_path}")
    company = json.loads(company_path.read_text(encoding="utf-8"))
    departments = ", ".join(company["departments"])
    add_reference(
        "REF-ORG-NEXACORE",
        "NexaCore Technologies Company Profile",
        "company",
        "Management",
        (
            f"{company['name']} is a fictional B2B software development, IT consulting, "
            f"and digital transformation company headquartered in {company['headquarters']}. "
            f"It has approximately {company['employee_count']} employees. "
            f"Departments: {departments}."
        ),
    )

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    date_range = manifest["date_range"]
    add_reference(
        "REF-DATASET-CATALOG",
        "NexaCore Dataset Catalog and Source-of-Truth Guide",
        "dataset_catalog",
        "Operations",
        (
            f"The NexaCore synthetic dataset contains {manifest['total_document_count']} "
            f"Markdown documents dated {date_range['earliest']} through "
            f"{date_range['latest']}. Document IDs use the format "
            "DOC-[three-letter department code]-[four-digit serial], for example "
            "DOC-IT-0042. Employee IDs use EMP- followed by three digits, for example "
            "EMP-001. The employees.json reference is the source of truth for "
            "employee IDs, names, job titles, and departments. projects.json is the "
            "source of truth for project IDs, client associations, budgets, status, "
            "and technology stacks. clients.json is the source of truth for client IDs "
            "and profiles. Markdown documents provide policies, procedures, incident "
            "records, and other operational context."
        ),
        created_at=date_range["earliest"],
        updated_at=date_range["latest"],
    )
    return references


def chunk_text(
    text: str,
    tokenizer: Any,
    chunk_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split text by model tokens while keeping a bounded overlap."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []

    chunks = []
    step = chunk_tokens - overlap_tokens
    for start in range(0, len(token_ids), step):
        chunk = tokenizer.decode(
            token_ids[start : start + chunk_tokens],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_tokens >= len(token_ids):
            break
    return chunks


def json_default(value: Any) -> str:
    """Convert YAML date values to JSON-compatible ISO strings."""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def write_jsonl_atomic(output_path: Path, records: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output_path.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            for record in records:
                temporary_file.write(
                    json.dumps(record, ensure_ascii=False, default=json_default) + "\n"
                )
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def build_embeddings(
    documents_dir: Path,
    output_path: Path,
    device: str,
    local_files_only: bool,
    chunk_tokens: int,
    overlap_tokens: int,
    batch_size: int,
) -> int:
    if not documents_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {documents_dir}")
    if chunk_tokens <= 0:
        raise ValueError("--chunk-tokens must be greater than zero")
    if overlap_tokens < 0 or overlap_tokens >= chunk_tokens:
        raise ValueError("--overlap-tokens must be non-negative and smaller than chunk size")
    if batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")

    document_paths = sorted(documents_dir.rglob("*.md"))
    if not document_paths:
        raise ValueError(f"No Markdown documents found in {documents_dir}")

    model = load_embedding_model(
        device=device,
        local_files_only=local_files_only,
    )
    tokenizer = model.tokenizer
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    max_content_tokens = model.max_seq_length - special_tokens
    effective_chunk_tokens = min(chunk_tokens, max_content_tokens)
    if effective_chunk_tokens <= overlap_tokens:
        raise ValueError(
            f"Model supports at most {max_content_tokens} content tokens; "
            "reduce overlap or use a smaller chunk size"
        )

    records: list[dict[str, Any]] = []
    passages: list[str] = []
    seen_document_ids: set[str] = set()

    source_documents = [parse_document(document_path) for document_path in document_paths]
    source_documents.extend(load_reference_documents())

    for metadata, body in source_documents:
        document_id = metadata["document_id"]
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("A source record has an invalid document_id")
        if document_id in seen_document_ids:
            raise ValueError(f"Duplicate document_id found: {document_id}")
        seen_document_ids.add(document_id)

        titled_body = f"{metadata['title']}\n\n{body}"
        chunks = chunk_text(
            titled_body,
            tokenizer,
            effective_chunk_tokens,
            overlap_tokens,
        )
        if not chunks:
            raise ValueError(f"{document_id} produced no text chunks")

        for chunk_index, chunk in enumerate(chunks, start=1):
            records.append(
                {
                    "chunk_id": f"{document_id}::chunk-{chunk_index:04d}",
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "text": chunk,
                    "metadata": metadata,
                }
            )
            passages.append(chunk)

    embeddings = model.encode_document(
        passages,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    if len(embeddings) != len(records):
        raise RuntimeError(
            f"Model returned {len(embeddings)} vectors for {len(records)} chunks"
        )

    for record, embedding in zip(records, embeddings):
        record["embedding"] = embedding.tolist()
        record["embedding_model"] = DEFAULT_MODEL_NAME

    write_jsonl_atomic(output_path, records)
    return len(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create local embeddings for NexaCore Markdown documents."
    )
    parser.add_argument("--documents", type=Path, default=DEFAULT_DOCUMENTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--chunk-tokens", type=int, default=420)
    parser.add_argument("--overlap-tokens", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Fail unless the model is already present in the local Hugging Face cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count = build_embeddings(
        documents_dir=args.documents,
        output_path=args.output,
        device=args.device,
        local_files_only=args.local_files_only,
        chunk_tokens=args.chunk_tokens,
        overlap_tokens=args.overlap_tokens,
        batch_size=args.batch_size,
    )
    print(f"Wrote {count} embedded chunks to {args.output}")


if __name__ == "__main__":
    main()
