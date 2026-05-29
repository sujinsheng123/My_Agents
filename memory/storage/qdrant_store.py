import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

import core.config as cfg


def _to_uuid(point_id: str) -> str:
    """确保 point_id 是合法 UUID，否则用 uuid5 生成确定性 UUID。"""
    try:
        uuid.UUID(point_id)
        return point_id
    except (ValueError, AttributeError):
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, point_id))


class QdrantStore:
    """Qdrant 向量存储。"""

    def __init__(self, collection: str = "default"):
        self.collection = collection
        self.client = QdrantClient(url=cfg.QDRANT_URL, api_key=cfg.QDRANT_API_KEY)
        self._ensure_collection()

    def _ensure_collection(self):
        if self.client.collection_exists(self.collection):
            # 检查维度是否匹配，不匹配则删除重建
            info = self.client.get_collection(self.collection)
            config = getattr(info, "config", None)
            if config and hasattr(config, "params"):
                vectors = getattr(config.params, "vectors", None)
                size = getattr(vectors, "size", None) if vectors else None
                if size is not None and size != cfg.EMBED_DIMENSIONS:
                    self.client.delete_collection(self.collection)
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=cfg.EMBED_DIMENSIONS,
                    distance=Distance.COSINE,
                ),
            )

    def upsert(self, point_id: str, vector: list[float], payload: dict) -> None:
        self.client.upsert(
            collection_name=self.collection,
            points=[PointStruct(id=_to_uuid(point_id), vector=vector, payload=payload)],
        )

    def upsert_batch(self, items: list[tuple[str, list[float], dict]]) -> None:
        points = [
            PointStruct(id=_to_uuid(pid), vector=vec, payload=pl) for pid, vec, pl in items
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, vector: list[float], k: int = 5) -> list[dict]:
        results = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=k,
        )
        return [
            {
                "id": r.id,
                "score": r.score,
                "payload": r.payload or {},
            }
            for r in results.points
        ]

    def delete(self, point_id: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=[_to_uuid(point_id)],
        )
