"""DocChunk — RAG 文档的基本存储单元。独立于记忆系统的 InfoUnit。"""

import uuid
from dataclasses import dataclass, field


@dataclass
class DocChunk:
    """RAG 文档块。仅限 RAG 系统使用，不得混入 InfoUnit。"""

    text: str
    source: str = "unknown"
    chunk_index: int = 0
    chunk_count: int = 0
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_payload(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "chunk_count": self.chunk_count,
            "id": self.id,
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "DocChunk":
        return cls(
            id=payload.get("id", str(uuid.uuid4())),
            text=payload.get("text", ""),
            source=payload.get("source", "unknown"),
            chunk_index=payload.get("chunk_index", 0),
            chunk_count=payload.get("chunk_count", 0),
        )
