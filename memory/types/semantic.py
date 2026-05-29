import json
import time

from memory.base import BaseMemory
from memory.embedding import EmbeddingService
from memory.storage.qdrant_store import QdrantStore
from memory.storage.neo4j_store import Neo4jStore
from memory.info_unit import InfoUnit, ScoredUnit


class SemanticMemory(BaseMemory):
    """语义记忆 — 知识图谱 + Qdrant。InfoUnit 是唯一存储和检索类型。"""

    QDRANT_COL = "semantic_memory"
    NEO4J_LABEL = "Knowledge"

    def __init__(self, embed: EmbeddingService):
        self.embed = embed
        self.qdrant = QdrantStore(self.QDRANT_COL)
        self.neo4j = Neo4jStore()

    def add(self, content: str, metadata: dict | None = None) -> str:
        meta = dict(metadata or {})
        unit = InfoUnit(
            content=content,
            user_name=meta.pop("user_name", "system"),
            importance=meta.pop("importance", 0.5),
            memory_type="semantic",
            **meta,
        )
        return self.add_unit(unit)

    def add_unit(self, unit: InfoUnit) -> str:
        vec = self.embed.embed(unit.content)
        self.qdrant.upsert(unit.id, vec, unit.to_payload())
        neo4j_props = unit.to_payload()
        neo4j_props["tags"] = json.dumps(neo4j_props["tags"], ensure_ascii=False)
        neo4j_props["metadata"] = json.dumps(neo4j_props["metadata"], ensure_ascii=False)
        self.neo4j.create_node(self.NEO4J_LABEL, neo4j_props)
        return unit.id

    def search(self, query: str, k: int = 5, user_name: str | None = None) -> list[ScoredUnit]:
        vec = self.embed.embed(query)
        results = self.qdrant.search(vec, k=max(k * 3, 15))
        now = time.time()

        scored: list[ScoredUnit] = []
        for r in results:
            p = r.get("payload", {})
            if user_name is not None and p.get("user_name", "system") != user_name:
                continue
            unit = InfoUnit.from_payload(p)
            scored.append(ScoredUnit(
                unit=unit,
                score=r["score"],
                weight=unit.weight(now),
                memory_type="semantic",
            ))

        scored.sort(key=lambda x: x.weight, reverse=True)
        for su in scored[:k]:
            su.unit.touch()
        return scored[:k]

    def delete(self, memory_id: str) -> bool:
        self.qdrant.delete(memory_id)
        self.neo4j.delete_node(memory_id)
        return True

    def clear(self) -> None:
        pass

    def relate(self, from_id: str, to_id: str, relation: str) -> None:
        self.neo4j.create_relationship(from_id, to_id, relation)

    def query_graph(self, node_id: str, relation: str | None = None) -> list[dict]:
        return self.neo4j.get_neighbors(node_id, relation)
