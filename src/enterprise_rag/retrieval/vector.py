
import json
from pathlib import Path

import faiss
import numpy as np

from ..ingestion.chunking import Chunk


class VectorStore:

    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("Vector dimension must be positive.")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[Chunk] = []

    def add(
        self,
        vectors: np.ndarray,
        chunks: list[Chunk],
    ) -> None:

        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Vectors must be a 2D array.")

        if vectors.shape[1] != self.dimension:
            raise ValueError("Vector dimension mismatch.")

        if vectors.shape[0] != len(chunks):
            raise ValueError("Number of vectors and chunks must match.")

        if not np.isfinite(vectors).all():
            raise ValueError("Vectors contain NaN or infinity.")

        if len(chunks) == 0:
            return

        self.index.add(np.ascontiguousarray(vectors))
        self.chunks.extend(chunks)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
    ) -> list[tuple[Chunk, float]]:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.index.ntotal == 0:
            return []

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32,
        ).reshape(1, -1)

        if query_vector.shape[1] != self.dimension:
            raise ValueError("Query vector dimension mismatch.")

        if not np.isfinite(query_vector).all():
            raise ValueError("Query vector contains NaN or infinity.")

        scores, indices = self.index.search(
            np.ascontiguousarray(query_vector),
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            results.append(
                (self.chunks[index], float(score))
            )

        return results

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path = directory / "faiss.index"
        chunks_path = directory / "chunks.json"

        # Save FAISS index
        faiss.write_index(
            self.index,
            str(index_path),
        )

        # Save associated chunks
        chunks_data = [
            {
                "source": chunk.source,
                "page_num": chunk.page_num,
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
            }
            for chunk in self.chunks
        ]

        with chunks_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                chunks_data,
                file,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":

        directory = Path(directory)

        index_path = directory / "faiss.index"
        chunks_path = directory / "chunks.json"

        if not index_path.exists():
            raise FileNotFoundError(index_path)

        if not chunks_path.exists():
            raise FileNotFoundError(chunks_path)

        # Load FAISS index
        index = faiss.read_index(str(index_path))

        # Load chunks
        with chunks_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            chunks_data = json.load(file)

        chunks = [
            Chunk(
                source=item["source"],
                page_num=item["page_num"],
                chunk_id=item["chunk_id"],
                text=item["text"],
            )
            for item in chunks_data
        ]

        if index.ntotal != len(chunks):
            raise ValueError(
                "FAISS index count does not match saved chunks."
            )

        store = cls(index.d)

        store.index = index
        store.chunks = chunks

        return store
