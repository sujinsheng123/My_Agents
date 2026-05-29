"""PipelineItem — GSSC 流水线基本单位。在 Gather→Select→Structure→Compress 之间流转。"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineItem:
    """GSSC 流水线基本单位。四个阶段以此为单位传递信息。

    Gather 产出, Select 打分排序, Structure 格式化, Compress 截断。
    """

    content: str
    source: str  # "memory" | "rag" | "notes" | "history"
    score: float = 0.0   # Select 阶段赋值：综合相关度 + 来源权重 + 时间衰减
    weight: float = 0.0  # 记忆系统专用：InfoUnit.weight（含 importance + 时间衰减）

    # 元数据
    item_id: str = ""
    user_name: str = ""
    importance: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def display_source(self) -> str:
        labels = {"memory": "记忆", "rag": "知识库", "notes": "笔记", "history": "对话"}
        return labels.get(self.source, self.source)

    @property
    def summary(self) -> str:
        return f"[{self.display_source}] score={self.score:.3f} | {self.content[:100]}"

    def __repr__(self) -> str:
        return f"PipelineItem(src={self.source}, score={self.score:.3f}, content={self.content[:40]}...)"
