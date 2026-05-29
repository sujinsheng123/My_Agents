import time
from memory.base import BaseMemory
from memory.info_unit import InfoUnit, ScoredUnit


class WorkingMemory(BaseMemory):
    """工作记忆 — 当前任务上下文，纯内存存储，使用 InfoUnit。"""

    def __init__(self, max_items: int = 20):
        self.max_items = max_items
        self._units: list[InfoUnit] = []

    def add(self, content: str, metadata: dict | None = None) -> str:
        meta = dict(metadata or {})
        unit = InfoUnit(
            content=content,
            user_name=meta.pop("user_name", "system"),
            importance=meta.pop("importance", 0.5),
            memory_type="working",
            **meta,
        )
        self._units.append(unit)
        if len(self._units) > self.max_items:
            self._units = self._units[-self.max_items:]
        return unit.id

    def search(self, query: str, k: int = 5, user_name: str | None = None) -> list[ScoredUnit]:
        query_lower = query.lower()
        now = time.time()
        matched = []
        for u in self._units:
            if user_name is not None and u.user_name != user_name:
                continue
            if query_lower in u.content.lower():
                matched.append(ScoredUnit(
                    unit=u, score=0.5, weight=u.weight(now), memory_type="working",
                ))
        matched.sort(key=lambda x: x.weight, reverse=True)
        return matched[-k:]

    def delete(self, memory_id: str) -> bool:
        before = len(self._units)
        self._units = [u for u in self._units if u.id != memory_id]
        return len(self._units) < before

    def clear(self) -> None:
        self._units.clear()
