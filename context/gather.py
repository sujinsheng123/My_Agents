"""Gather — 汇集信息：从对话历史、记忆系统、RAG、笔记中收集相关上下文。"""

from context.pipeline_item import PipelineItem
from memory.manager import MemoryManager
from memory.embedding import EmbeddingService


class Gatherer:
    """信息汇集器 — 各数据源统一产出 PipelineItem 列表。"""

    def __init__(
        self,
        memory: MemoryManager | None = None,
        embed: EmbeddingService | None = None,
    ):
        self.memory = memory or MemoryManager()
        self.embed = embed or EmbeddingService()

    def gather(
        self,
        query: str,
        user_name: str = "system",
        history: list[dict] | None = None,
        k: int = 5,
    ) -> dict[str, list[PipelineItem]]:
        """汇集多源信息，统一转为 PipelineItem。"""
        result: dict[str, list[PipelineItem]] = {}

        # 1. 对话历史
        if history:
            items = []
            for m in history[-k:]:
                content = m.get("content", "")
                if content:
                    items.append(PipelineItem(
                        content=content[:300],
                        source="history",
                        user_name=user_name,
                    ))
            if items:
                result["history"] = items

        # 2. 记忆系统
        try:
            scored_units = self.memory.recall_all(query, user_name=user_name, k=k)
            if scored_units:
                result["memory"] = [
                    PipelineItem(
                        content=su.content,
                        source="memory",
                        weight=su.weight,
                        user_name=su.user_name,
                        importance=su.importance,
                        item_id=su.id,
                        metadata={"scored_unit": su},
                    )
                    for su in scored_units
                ]
        except Exception:
            pass

        # 3. RAG 文档
        try:
            from memory.rag.retriever import Retriever
            retriever = Retriever(self.embed)
            docs = retriever.retrieve(query, k=k)
            if docs:
                result["rag"] = [
                    PipelineItem(
                        content=d.get("payload", {}).get("text", ""),
                        source="rag",
                        item_id=d.get("id", ""),
                        metadata={"doc": d},
                    )
                    for d in docs
                ]
        except Exception:
            pass

        # 4. 笔记
        try:
            from memory.storage.sqlite_store import SqliteStore
            store = SqliteStore()
            notes = store.search_notes(query)
            if notes:
                result["notes"] = [
                    PipelineItem(
                        content=f"{n['title']}: {n['content'][:200]}",
                        source="notes",
                        item_id=n["id"],
                        metadata={"note": n},
                    )
                    for n in notes[:k]
                ]
        except Exception:
            pass

        return result
