from sentence_transformers import SentenceTransformer
from numpy import float32
from numpy.typing import NDArray

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def load_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = "cpu",
    local_files_only: bool = False,
) -> SentenceTransformer:
    """Load an embedding model; weights are downloaded only if not cached."""
    return SentenceTransformer(
        model_name,
        device=device,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )


def encode_queries(
    model: SentenceTransformer,
    queries: list[str],
    batch_size: int = 32,
    model_name: str = DEFAULT_MODEL_NAME,
) -> NDArray[float32]:
    """Encode queries using the retrieval instruction required by the model."""
    if model_name == DEFAULT_MODEL_NAME:
        embeddings = model.encode_query(
            queries,
            prompt=QUERY_INSTRUCTION,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    elif model_name == "Qwen/Qwen3-Embedding-0.6B":
        embeddings = model.encode(
            queries,
            prompt_name="query",
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    else:
        raise ValueError(f"No query encoding configuration for model {model_name!r}")
    return embeddings
