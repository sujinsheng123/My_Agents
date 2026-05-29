from memory.embedding import EmbeddingService
from memory.storage.qdrant_store import QdrantStore


class Retriever:
    """向量检索器 — 文档检索 + 上下文组织。"""

    QDRANT_COL = "documents"

    def __init__(self, embed: EmbeddingService | None = None):
        self.embed = embed or EmbeddingService()
        self.qdrant = QdrantStore(self.QDRANT_COL)

    def index(self, chunks: list[dict], source: str = "") -> str:
        """将文档块向量化并存入 Qdrant。返回摄入摘要。"""
        import uuid
        texts = [c["text"] for c in chunks]
        vectors = self.embed.embed_batch(texts)
        items = []
        for chunk, vec in zip(chunks, vectors):
            pid = str(uuid.uuid4())
            items.append((pid, vec, {
                "text": chunk["text"],
                "source": chunk.get("source", source),
                "chunk_index": chunk.get("chunk_index", 0),
            }))
        self.qdrant.upsert_batch(items)
        return f"已索引 {len(chunks)} 个文档块"

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        """检索与 query 最相关的文档块。"""
        vec = self.embed.embed(query)
        return self.qdrant.search(vec, k=k)

    def build_context(self, results: list[dict]) -> str:
        """将检索结果拼接为 LLM 上下文。"""
        parts = []
        for r in results:
            src = r["payload"].get("source", "?")
            text = r["payload"].get("text", "")
            parts.append(f"[来源: {src} | 相关度: {r['score']:.3f}]\n{text}")
        return "\n\n---\n\n".join(parts)
