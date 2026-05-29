from openai import OpenAI
import core.config as cfg


class EmbeddingService:
    """百炼 DashScope Embedding — OpenAI 兼容模式。"""

    def __init__(self):
        self.client = OpenAI(
            api_key=cfg.DASHSCOPE_API_KEY,
            base_url=cfg.EMBED_BASE_URL,
        )
        self.model = cfg.EMBED_MODEL_NAME
        self.dimensions = cfg.EMBED_DIMENSIONS

    def embed(self, text: str) -> list[float]:
        resp = self.client.embeddings.create(
            model=self.model,
            input=text,
            dimensions=self.dimensions,
        )
        return resp.data[0].embedding

    def embed_batch(self, texts: list[str], batch_size: int = 10) -> list[list[float]]:
        """批量向量化，自动分片避免超出 DashScope 的单次限制（~10条）。"""
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            resp = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self.dimensions,
            )
            all_vectors.extend(d.embedding for d in resp.data)
        return all_vectors
