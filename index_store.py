import json
import re
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import settings
from ingestion import Chunk

RECIPROCAL_RANK_CONSTANT = 60
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class HybridIndex:
    def __init__(self, chunks, dense_index, embedder):
        self.chunks = chunks
        self.dense_index = dense_index
        self.embedder = embedder
        self.sparse_index = BM25Okapi([tokenize(chunk.text) for chunk in chunks])

    @classmethod
    def build(cls, chunks):
        embedder = SentenceTransformer(settings.embedding_model)
        vectors = embedder.encode(
            [chunk.text for chunk in chunks],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype("float32")
        dense_index = faiss.IndexFlatIP(vectors.shape[1])
        dense_index.add(vectors)
        return cls(chunks, dense_index, embedder)

    def save(self, index_dir):
        directory = Path(index_dir)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.dense_index, str(directory / "dense.faiss"))
        serialized = json.dumps([asdict(chunk) for chunk in self.chunks])
        (directory / "chunks.json").write_text(serialized, encoding="utf-8")

    @classmethod
    def load(cls, index_dir):
        directory = Path(index_dir)
        dense_index = faiss.read_index(str(directory / "dense.faiss"))
        raw_chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in raw_chunks]
        return cls(chunks, dense_index, SentenceTransformer(settings.embedding_model))

    def dense_search(self, query, limit):
        prefix = BGE_QUERY_INSTRUCTION if "bge" in settings.embedding_model.lower() else ""
        query_vector = self.embedder.encode(
            [prefix + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        _, positions = self.dense_index.search(query_vector, min(limit, len(self.chunks)))
        return [int(position) for position in positions[0] if position >= 0]

    def sparse_search(self, query, limit):
        scores = self.sparse_index.get_scores(tokenize(query))
        ranked = np.argsort(scores)[::-1][:limit]
        return [int(position) for position in ranked if scores[position] > 0]

    def hybrid_search(self, query, limit, source=None):
        fused_scores = {}
        rankings = (
            self.dense_search(query, settings.dense_candidates),
            self.sparse_search(query, settings.sparse_candidates),
        )
        for ranking in rankings:
            for rank, position in enumerate(ranking):
                fused_scores[position] = fused_scores.get(position, 0.0) + 1.0 / (
                    RECIPROCAL_RANK_CONSTANT + rank + 1
                )
        ordered_positions = sorted(fused_scores, key=fused_scores.get, reverse=True)
        results = [self.chunks[position] for position in ordered_positions]
        if source:
            results = [chunk for chunk in results if chunk.source == source]
        return results[:limit]
