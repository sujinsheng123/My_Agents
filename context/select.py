"""Select — 根据得分选择信息：综合来源权重、语义相关度、记忆权重排序。"""

from context.pipeline_item import PipelineItem
from memory.embedding import EmbeddingService


class Selector:
    """信息选择器 — 输入 PipelineItem 列表，输出打分排序后的 PipelineItem 列表。"""

    def __init__(self, embed: EmbeddingService | None = None):
        self.embed = embed or EmbeddingService()

    def select(
        self,
        gathered: dict[str, list[PipelineItem]],
        query: str,
        top_k: int = 10,
    ) -> list[PipelineItem]:
        """对所有 PipelineItem 打分，返回 top_k。"""
        query_vec = self.embed.embed(query)

        for items in gathered.values():
            for item in items:
                item.score = self._score(item, query_vec)

        # 扁平化并按 score 降序
        all_items = [item for items in gathered.values() for item in items]
        all_items.sort(key=lambda x: x.score, reverse=True)
        return all_items[:top_k]

    def _score(self, item: PipelineItem, query_vec: list[float]) -> float:
        score = 0.0

        # 来源基础权重：记忆 > RAG > 笔记 > 历史
        source_weights = {"memory": 0.8, "rag": 0.7, "notes": 0.5, "history": 0.4}
        score += source_weights.get(item.source, 0.3)

        # 语义相关度
        if item.content:
            try:
                content_vec = self.embed.embed(item.content[:500])
                score += self._cosine_sim(query_vec, content_vec) * 2.0
            except Exception:
                pass

        # 记忆系统：直接使用 weight（已含 importance + 时间衰减）
        if item.source == "memory" and item.weight > 0:
            score += item.weight

        return score

    @staticmethod
    def _cosine_sim(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
