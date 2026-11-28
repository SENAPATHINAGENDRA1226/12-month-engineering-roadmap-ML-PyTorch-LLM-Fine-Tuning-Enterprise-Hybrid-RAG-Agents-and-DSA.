"""Document chunking and Qdrant dense/sparse upsert starter."""

from collections.abc import Iterable
from uuid import uuid4

from qdrant_client import QdrantClient, models


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


def upsert_chunks(
    client: QdrantClient,
    collection_name: str,
    chunks: Iterable[str],
    dense_vectors: Iterable[list[float]],
    sparse_vectors: Iterable[models.SparseVector],
) -> None:
    points = []
    for text, dense, sparse in zip(
        chunks, dense_vectors, sparse_vectors, strict=True
    ):
        points.append(
            models.PointStruct(
                id=str(uuid4()),
                vector={"dense": dense, "sparse": sparse},
                payload={"text": text},
            )
        )
    if points:
        client.upsert(collection_name=collection_name, points=points)


def main() -> None:
    raise NotImplementedError(
        "Load source documents, configure embeddings and a Qdrant collection, "
        "then call upsert_chunks."
    )


if __name__ == "__main__":
    main()
