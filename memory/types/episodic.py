import json
import time

from memory.base import BaseMemory
from memory.embedding import EmbeddingService
from memory.storage.qdrant_store import QdrantStore
from memory.storage.neo4j_store import Neo4jStore
from memory.info_unit import InfoUnit, ScoredUnit


class EpisodicMemory(BaseMemory):
    """情节记忆 — Qdrant + Neo4j。InfoUnit 是唯一存储和检索类型。"""

    QDRANT_COL = "episodic_memory"
    NEO4J_LABEL = "Episode"

    def __init__(self, embed: EmbeddingService):
        self.embed = embed
        self.qdrant = QdrantStore(self.QDRANT_COL)
        self.neo4j = Neo4jStore()

    # === 写入 ===

    def add(self, content: str, metadata: dict | None = None) -> str:
        meta = dict(metadata or {})
        unit = InfoUnit(
            content=content,
            user_name=meta.pop("user_name", "system"),
            importance=meta.pop("importance", InfoUnit.estimate_importance(content)),
            memory_type="episodic",
            **meta,
        )
        return self.add_unit(unit)

    def add_unit(self, unit: InfoUnit) -> str:
        vec = self.embed.embed(unit.content)
        # Qdrant 存完整 payload（支持嵌套）
        self.qdrant.upsert(unit.id, vec, unit.to_payload())
        # Neo4j 存扁平属性（序列化复杂字段）
        neo4j_props = unit.to_payload()
        neo4j_props["tags"] = json.dumps(neo4j_props["tags"], ensure_ascii=False)
        neo4j_props["metadata"] = json.dumps(neo4j_props["metadata"], ensure_ascii=False)
        self.neo4j.create_node(self.NEO4J_LABEL, neo4j_props)
        # 建立相似关系
        similar = self.qdrant.search(vec, k=3)
        for s in similar:
            if s["id"] != unit.id and s["score"] > 0.75:
                self.neo4j.create_relationship(unit.id, s["id"], "SIMILAR_TO")
        return unit.id

    # === 检索 ===

    def search(self, query: str, k: int = 5, user_name: str | None = None) -> list[ScoredUnit]:
        """语义检索，返回 ScoredUnit 列表。user_name 为 None 时不过滤。"""
        vec = self.embed.embed(query)
        results = self.qdrant.search(vec, k=max(k * 3, 15))
        now = time.time()

        scored: list[ScoredUnit] = []
        for r in results:
            p = r.get("payload", {})
            # user_name 过滤在取 top-K 之前执行
            if user_name is not None and p.get("user_name", "system") != user_name:
                continue
            unit = InfoUnit.from_payload(p)
            su = ScoredUnit(
                unit=unit,
                score=r["score"],
                weight=unit.weight(now),
                memory_type="episodic",
            )
            scored.append(su)

        # 按 weight 降序（重要性高 + 时间近的排前面）
        scored.sort(key=lambda x: x.weight, reverse=True)
        # touch top-K
        for su in scored[:k]:
            su.unit.touch()
        return scored[:k]

    # === 删除 ===

    def delete(self, memory_id: str) -> bool:
        self.qdrant.delete(memory_id)
        self.neo4j.delete_node(memory_id)
        return True

    def clear(self) -> None:
        pass
