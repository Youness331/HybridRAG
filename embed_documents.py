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

    for document_path in document_paths:
        metadata, body = parse_document(document_path)
        document_id = metadata["document_id"]
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"{document_path} has an invalid document_id")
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
            raise ValueError(f"{document_path} produced no text chunks")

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

    embeddings = model.encode(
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
