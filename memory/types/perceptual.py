import json
import time
from memory.base import BaseMemory
from memory.info_unit import InfoUnit, ScoredUnit
from memory.storage.sqlite_store import SqliteStore


class PerceptualMemory(BaseMemory):
    """感知记忆 — 原始观测数据日志，SQLite KV 持久化，使用 InfoUnit。

    适合存储 Agent 的原始感知流：时间戳日志、对话快照、API 调用记录等。
    特点是按时间序追加，通过 ID 精确查询，或关键词搜索。
    """

    def __init__(self, store: SqliteStore | None = None):
        self.store = store or SqliteStore()

    def add(self, content: str, metadata: dict | None = None) -> str:
        meta = dict(metadata or {})
        unit = InfoUnit(
            content=content,
            user_name=meta.pop("user_name", "system"),
            memory_type="perceptual",
            **meta,
        )
        self.store.put(f"perc:{unit.id}:content", unit.content)
        self.store.put(f"perc:{unit.id}:meta", json.dumps(unit.to_payload(), ensure_ascii=False))
        return unit.id

    def search(self, query: str = "", k: int = 10, user_name: str | None = None) -> list[ScoredUnit]:
        """按关键词搜索感知记忆。空 query 返回最近的记录。"""
        # 扫描 perc: 前缀的所有 key，取 meta 中包含的记录
        meta_keys = self.store.list_keys("perc:", limit=500)
        results: list[ScoredUnit] = []

        for key in meta_keys:
            if not key.endswith(":meta"):
                continue
            meta_str = self.store.get(key)
            if not meta_str:
                continue
            try:
                payload = json.loads(meta_str)
            except json.JSONDecodeError:
                continue

            # user_name 过滤
            if user_name is not None and payload.get("user_name", "system") != user_name:
                continue

            # 关键词匹配
            content = payload.get("content", "")
            if query and query.lower() not in content.lower():
                continue

            unit = InfoUnit.from_payload(payload)
            results.append(ScoredUnit(
                unit=unit,
                score=0.5,
                weight=unit.weight(time.time()),
                memory_type="perceptual",
            ))

        results.sort(key=lambda x: x.unit.created_at, reverse=True)
        return results[:k]

    def get(self, memory_id: str) -> InfoUnit | None:
        # 先尝试完整 UUID
        content = self.store.get(f"perc:{memory_id}:content")
        if content is not None:
            meta_str = self.store.get(f"perc:{memory_id}:meta")
            if meta_str:
                return InfoUnit.from_payload(json.loads(meta_str))
            return InfoUnit(content=content, memory_type="perceptual")
        # 短 ID 前缀匹配
        meta_keys = self.store.list_keys("perc:", limit=500)
        for key in meta_keys:
            if key.startswith(f"perc:{memory_id}") and key.endswith(":meta"):
                meta_str = self.store.get(key)
                if meta_str:
                    return InfoUnit.from_payload(json.loads(meta_str))
        return None

    def get_all(self, user_name: str | None = None, limit: int = 50) -> list[InfoUnit]:
        """列出最近的所有感知记录。"""
        meta_keys = self.store.list_keys("perc:", limit=limit * 2)
        units = []
        for key in meta_keys:
            if not key.endswith(":meta"):
                continue
            meta_str = self.store.get(key)
            if not meta_str:
                continue
            try:
                payload = json.loads(meta_str)
            except json.JSONDecodeError:
                continue
            if user_name is not None and payload.get("user_name", "system") != user_name:
                continue
            units.append(InfoUnit.from_payload(payload))
        units.sort(key=lambda x: x.created_at, reverse=True)
        return units[:limit]

    def delete(self, memory_id: str) -> bool:
        self.store.delete_kv(f"perc:{memory_id}:content")
        self.store.delete_kv(f"perc:{memory_id}:meta")
        return True

    def clear(self) -> None:
        pass
