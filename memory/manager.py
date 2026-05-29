from memory.base import BaseMemory
from memory.embedding import EmbeddingService
from memory.info_unit import InfoUnit, ScoredUnit
from memory.types.working import WorkingMemory
from memory.types.episodic import EpisodicMemory
from memory.types.semantic import SemanticMemory
from memory.types.perceptual import PerceptualMemory
from memory.storage.sqlite_store import SqliteStore


class MemoryManager:
    """记忆管理器 — 统一入口。所有检索返回 ScoredUnit 列表。"""

    def __init__(self, embed: EmbeddingService | None = None):
        self.embed = embed or EmbeddingService()
        self.sqlite = SqliteStore()
        self.working = WorkingMemory()
        self.episodic = EpisodicMemory(self.embed)
        self.semantic = SemanticMemory(self.embed)
        self.perceptual = PerceptualMemory(self.sqlite)

    # === 存储 ===

    def remember(
        self,
        content: str,
        memory_type: str = "episodic",
        user_name: str = "system",
        importance: float | None = None,
        metadata: dict | None = None,
    ) -> str:
        if importance is None:
            importance = InfoUnit.estimate_importance(content)
        meta = {"user_name": user_name, "importance": importance, **(metadata or {})}
        return self._get_memory(memory_type).add(content, meta)

    def remember_unit(self, unit: InfoUnit) -> str:
        target = self._get_memory(unit.memory_type)
        if hasattr(target, "add_unit"):
            return target.add_unit(unit)
        return target.add(unit.content)

    # === 检索 ===

    def recall(
        self,
        query: str,
        memory_type: str = "episodic",
        k: int = 5,
        user_name: str | None = None,
    ) -> list[ScoredUnit]:
        """检索指定类型记忆，返回 ScoredUnit 列表。user_name 为 None 时不过滤。"""
        target = self._get_memory(memory_type)
        return target.search(query, k=k, user_name=user_name)

    def recall_all(
        self, query: str, user_name: str = "system", k: int = 5
    ) -> list[ScoredUnit]:
        """跨 episodic + semantic 检索，按 weight 合并排序。"""
        all_results: list[ScoredUnit] = []
        for mem_type in ("episodic", "semantic"):
            try:
                results = self.recall(query, mem_type, k=k, user_name=user_name)
                all_results.extend(results)
            except Exception:
                pass
        all_results.sort(key=lambda x: x.weight, reverse=True)
        return all_results[:k]

    # === 删除 ===

    def forget(self, memory_id: str, memory_type: str = "episodic") -> bool:
        return self._get_memory(memory_type).delete(memory_id)

    # === 内部 ===

    def _get_memory(self, memory_type: str) -> BaseMemory:
        mapping: dict[str, BaseMemory] = {
            "working": self.working,
            "episodic": self.episodic,
            "semantic": self.semantic,
            "perceptual": self.perceptual,
        }
        if memory_type not in mapping:
            raise ValueError(f"未知记忆类型: {memory_type}")
        return mapping[memory_type]
