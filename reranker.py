from sentence_transformers import CrossEncoder

from config import settings


class Reranker:
    def __init__(self):
        self.model = CrossEncoder(settings.reranker_model)

    def rerank(self, query, chunks, top_k):
        if not chunks:
            return []
        scores = self.model.predict([(query, chunk.text) for chunk in chunks])
        ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [chunk for chunk, _ in ranked[:top_k]]
