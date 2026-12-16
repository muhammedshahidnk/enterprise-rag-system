

import hashlib
import sqlite3
import time
from collections import deque
from pathlib import Path

import numpy as np
from google.genai import types

from ..ingestion.chunking import Chunk
from ..retrieval.vector import VectorStore


class Gemini_Embedding:
    def __init__(
        self,
        model_name: str = "gemini-embedding-2",
        dimension: int = 768,
        cache_path: str | Path | None = None,
        tokens_per_minute: int = 24_000,
        max_batch_tokens: int = 5_000,
    ):
        self.model_name = model_name
        self.dimension = dimension
        self.client = None
        self.cache_path = Path(cache_path) if cache_path else None
        self.tokens_per_minute = tokens_per_minute
        self.max_batch_tokens = max_batch_tokens
        self._recent_token_batches: deque[tuple[float, int]] = deque()

    def set_client(self, client):
        self.client = client

    def _cache_key(self, text: str, task_type: str) -> str:
        cache_value = f"{self.model_name}\0{self.dimension}\0{task_type}\0{text}"
        return hashlib.sha256(cache_value.encode("utf-8")).hexdigest()

    @staticmethod
    def _as_content(text: str) -> types.Content:
        return types.Content(parts=[types.Part.from_text(text=text)])

    def _wait_for_tpm_budget(self, token_count: int) -> None:
        while True:
            now = time.monotonic()
            while self._recent_token_batches and now - self._recent_token_batches[0][0] >= 60:
                self._recent_token_batches.popleft()

            used_tokens = sum(count for _, count in self._recent_token_batches)
            if used_tokens + token_count <= self.tokens_per_minute:
                self._recent_token_batches.append((now, token_count))
                return

            wait_seconds = 60 - (now - self._recent_token_batches[0][0]) + 1
            print(f"Gemini embedding TPM budget reached; waiting {wait_seconds:.0f}s.")
            time.sleep(wait_seconds)

    def _embed_texts(self, texts: list[str], task_type: str) -> np.ndarray:
        if self.client is None:
            raise ValueError("Client is not set. Please set the client using set_client method.")

        if not texts:
            return np.empty((0, self.dimension), dtype="float32")

        connection = None
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.cache_path)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (cache_key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
            )

        try:
            keys = [self._cache_key(text, task_type) for text in texts]
            vectors: list[np.ndarray | None] = [None] * len(texts)
            missing_indices: list[int] = []

            for index, cache_key in enumerate(keys):
                row = (
                    connection.execute(
                        "SELECT vector FROM embeddings WHERE cache_key = ?", (cache_key,)
                    ).fetchone()
                    if connection is not None
                    else None
                )
                if row is None:
                    missing_indices.append(index)
                else:
                    vectors[index] = np.frombuffer(row[0], dtype="float32").copy()

            cursor = 0
            while cursor < len(missing_indices):
                batch_end = min(cursor + 32, len(missing_indices))
                batch_indices = missing_indices[cursor:batch_end]
                batch_texts = [texts[index] for index in batch_indices]
                token_count = self.client.models.count_tokens(
                    model=self.model_name,
                    contents=batch_texts,
                ).total_tokens

                while token_count > self.max_batch_tokens and len(batch_indices) > 1:
                    batch_end = cursor + max(1, len(batch_indices) // 2)
                    batch_indices = missing_indices[cursor:batch_end]
                    batch_texts = [texts[index] for index in batch_indices]
                    token_count = self.client.models.count_tokens(
                        model=self.model_name,
                        contents=batch_texts,
                    ).total_tokens

                if token_count > self.max_batch_tokens:
                    raise ValueError(
                        f"A single text uses {token_count} tokens, above the configured "
                        f"batch limit of {self.max_batch_tokens}. Reduce the chunk size."
                    )

                self._wait_for_tpm_budget(token_count)
                response = self.client.models.embed_content(
                    model=self.model_name,
                    contents=[self._as_content(text) for text in batch_texts],
                    config={
                        "output_dimensionality": self.dimension,
                    },
                )
                response_embeddings = response.embeddings or []
                if len(response_embeddings) != len(batch_indices):
                    print(
                        f"Gemini returned {len(response_embeddings)} vectors for "
                        f"{len(batch_indices)} separate inputs; retrying individually."
                    )
                    for index in batch_indices:
                        text = texts[index]
                        single_token_count = self.client.models.count_tokens(
                            model=self.model_name,
                            contents=text,
                        ).total_tokens
                        if single_token_count > self.max_batch_tokens:
                            raise ValueError(
                                f"A single text uses {single_token_count} tokens, above the "
                                f"configured batch limit of {self.max_batch_tokens}. Reduce the chunk size."
                            )

                        self._wait_for_tpm_budget(single_token_count)
                        single_response = self.client.models.embed_content(
                            model=self.model_name,
                            contents=self._as_content(text),
                            config={
                                "output_dimensionality": self.dimension,
                            },
                        )
                        single_embeddings = single_response.embeddings or []
                        if len(single_embeddings) != 1:
                            raise RuntimeError(
                                f"Gemini returned {len(single_embeddings)} vectors for one text "
                                f"at input index {index}."
                            )

                        vector = np.asarray(single_embeddings[0].values, dtype="float32")
                        if vector.shape != (self.dimension,):
                            raise RuntimeError(
                                f"Gemini returned a {vector.size}-dimension vector; "
                                f"expected {self.dimension}."
                            )
                        vectors[index] = vector
                        if connection is not None:
                            connection.execute(
                                "INSERT OR REPLACE INTO embeddings (cache_key, vector) VALUES (?, ?)",
                                (keys[index], vector.tobytes()),
                            )

                    if connection is not None:
                        connection.commit()
                    cursor = batch_end
                    continue

                for index, cache_key, embedding in zip(
                    batch_indices,
                    (keys[index] for index in batch_indices),
                    response_embeddings,
                ):
                    vector = np.asarray(embedding.values, dtype="float32")
                    if vector.shape != (self.dimension,):
                        raise RuntimeError(
                            f"Gemini returned a {vector.size}-dimension vector; "
                            f"expected {self.dimension}."
                        )
                    vectors[index] = vector
                    if connection is not None:
                        connection.execute(
                            "INSERT OR REPLACE INTO embeddings (cache_key, vector) VALUES (?, ?)",
                            (cache_key, vector.tobytes()),
                        )

                if connection is not None:
                    connection.commit()
                cursor = batch_end

            vectors_array = np.asarray(vectors, dtype="float32")
        finally:
            if connection is not None:
                connection.close()

        norms = np.linalg.norm(vectors_array, axis=1, keepdims=True)
        return vectors_array / np.maximum(norms, 1e-12)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed_texts(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_texts([text], "RETRIEVAL_QUERY")[0]

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._embed_texts(texts, "RETRIEVAL_QUERY")


def build_store(chunks: list[Chunk], embedder: Gemini_Embedding) -> VectorStore:
    if not chunks:
        raise ValueError("Cannot build a vector store without document chunks.")
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    store = VectorStore(vectors.shape[1])
    store.add(vectors, chunks)
    return store


# def search_in_store(store: VectorStore, embedder: Gemini_Embedding, query: str, top_k: int) -> list[dict]:
#     query_vector = embedder.embed_query(query)
#     results = store.search(query_vector, top_k)
#     return [{"chunk": chunk, "score": score} for chunk, score in results]

