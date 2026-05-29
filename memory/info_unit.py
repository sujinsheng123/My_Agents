"""InfoUnit — 记忆系统的基本存储单元。包含重要性评分和时间衰减机制。

记忆系统（episodic / semantic / working / perceptual）以 InfoUnit 为唯一流通货币。
RAG 使用 DocChunk（memory/rag/doc_unit.py），笔记使用 NoteEntry（tools/builtin/note_tool.py 内置）。
二者不得混用 InfoUnit。
"""

import time
import uuid
from dataclasses import dataclass, field


@dataclass
class InfoUnit:
    """信息基本单元。仅限记忆系统使用。"""

    content: str
    user_name: str = "system"
    importance: float = 0.5  # 0.0 ~ 1.0，越高越重要
    memory_type: str = "episodic"  # working / episodic / semantic / perceptual
    source: str = "conversation"  # conversation
    tags: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    # 自动字段
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0

    def __repr__(self) -> str:
        return f"InfoUnit(id={self.id[:8]}, user={self.user_name}, imp={self.importance:.2f}, content={self.content[:40]}...)"

    # ---- 权重计算 ----

    def weight(self, current_time: float | None = None) -> float:
        """当前综合权重 = 重要性 × 时间衰减 × 访问加成。

        时间衰减：半衰期 7 天
        访问加成：访问次数越多、越近，加成越高
        """
        now = current_time or time.time()
        age_hours = max((now - self.created_at) / 3600, 0)
        decay = 0.5 ** (age_hours / 168)  # 7 天半衰

        access_age_hours = max((now - self.last_accessed) / 3600, 0)
        access_recency = 0.5 ** (access_age_hours / 24)  # 1 天半衰
        access_boost = 1.0 + 0.3 * (self.access_count ** 0.5) * access_recency

        return self.importance * decay * access_boost

    def touch(self) -> None:
        """记录一次访问。"""
        self.last_accessed = time.time()
        self.access_count += 1

    # ---- 序列化 ----

    def to_payload(self) -> dict:
        """转为 Qdrant payload / Neo4j properties。"""
        return {
            "id": self.id,
            "content": self.content,
            "user_name": self.user_name,
            "importance": self.importance,
            "memory_type": self.memory_type,
            "source": self.source,
            "tags": self.tags,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "metadata": self.metadata,
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "InfoUnit":
        return cls(
            id=payload.get("id", str(uuid.uuid4())),
            content=payload.get("content", ""),
            user_name=payload.get("user_name", "default"),
            importance=payload.get("importance", 0.5),
            memory_type=payload.get("memory_type", "episodic"),
            source=payload.get("source", "conversation"),
            tags=payload.get("tags", []),
            metadata=payload.get("metadata", {}),
            created_at=payload.get("created_at", time.time()),
            last_accessed=payload.get("last_accessed", time.time()),
            access_count=payload.get("access_count", 0),
        )

    # ---- 重要性评估 ----

    @staticmethod
    def estimate_importance(content: str) -> float:
        """启发式估算重要性（不依赖 LLM）。"""
        score = 0.5
        indicators = {
            "重要": 0.3, "关键": 0.3, "必须": 0.25, "核心": 0.25,
            "记住": 0.2, "别忘了": 0.2, "注意": 0.15, "会议": 0.15,
            "截止": 0.2, "ddl": 0.2, "项目": 0.1, "架构": 0.1,
            "!!!": 0.3, "紧急": 0.3, "bug": 0.2, "fix": 0.15,
            "不重要": -0.2, "随便": -0.1, "测试": -0.05,
        }
        for keyword, boost in indicators.items():
            if keyword in content.lower():
                score += boost
        return max(0.1, min(1.0, score))


# ============================================================
# ScoredUnit — 检索结果包装器，记忆系统的对外返回类型
# ============================================================

@dataclass
class ScoredUnit:
    """检索结果 — 包装 InfoUnit + 查询时的 score / weight。记忆系统对外统一返回此类型。"""

    unit: InfoUnit
    score: float = 0.0   # 语义相似度
    weight: float = 0.0  # 综合权重 = importance × 衰减 × 访问加成
    memory_type: str = "episodic"

    @property
    def id(self) -> str: return self.unit.id

    @property
    def content(self) -> str: return self.unit.content

    @property
    def user_name(self) -> str: return self.unit.user_name

    @property
    def importance(self) -> float: return self.unit.importance

    def __repr__(self) -> str:
        return (
            f"ScoredUnit(id={self.id[:8]}, user={self.user_name}, "
            f"score={self.score:.3f}, weight={self.weight:.3f}, "
            f"content={self.content[:40]}...)"
        )

    def summary(self) -> str:
        """单行摘要，供 memory_tool / console 输出。"""
        return (
            f"[{self.id[:8]}] score={self.score:.3f} weight={self.weight:.3f} "
            f"imp={self.importance:.2f} | {self.content[:120]}"
        )
