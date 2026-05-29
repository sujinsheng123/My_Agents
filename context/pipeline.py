"""GSSC Pipeline — Gather → Select → Structure → Compress 上下文工程管线。

数据流：
  Gather  产出 dict[str, list[PipelineItem]]
    ↓
  Select  产出 list[PipelineItem]（已打分排序）
    ↓
  Structure 产出 str（Markdown 格式化上下文）
    ↓
  Compress 产出 str（超限截断后）
    ↓
  注入 Agent system prompt
"""

from context.pipeline_item import PipelineItem
from context.gather import Gatherer
from context.select import Selector
from context.structure import Structurer
from context.compress import Compressor
from memory.embedding import EmbeddingService
from memory.manager import MemoryManager


class GSSCPipeline:
    """GSSC 上下文工程管线。PipelineItem 是四个阶段间的唯一流通单位。"""

    def __init__(
        self,
        user_name: str = "system",
        embed: EmbeddingService | None = None,
        memory: MemoryManager | None = None,
        top_k: int = 10,
        max_tokens: int = 4000,
    ):
        self.user_name = user_name
        self.embed = embed or EmbeddingService()
        self.memory = memory or MemoryManager(self.embed)
        self.top_k = top_k
        self.max_tokens = max_tokens

        self.gatherer = Gatherer(self.memory, self.embed)
        self.selector = Selector(self.embed)
        self.structurer = Structurer()
        self.compressor = Compressor(max_tokens)

        # 缓存最近的管线结果，供调试查看
        self.last_gathered: dict[str, list[PipelineItem]] = {}
        self.last_selected: list[PipelineItem] = []

    def run(self, query: str, history: list[dict] | None = None) -> str:
        # G: 汇集 → dict[str, list[PipelineItem]]
        gathered = self.gatherer.gather(query, self.user_name, history)
        self.last_gathered = gathered
        if not gathered:
            return ""

        # S: 选择 → list[PipelineItem]（已打分排序）
        selected = self.selector.select(gathered, query, self.top_k)
        self.last_selected = selected
        if not selected:
            return ""

        # S: 结构化 → str
        context = self.structurer.structure(selected, query)

        # C: 压缩 → str
        context = self.compressor.compress(context, selected)
        return context

    @property
    def stats(self) -> dict:
        return {
            "gathered_sources": list(self.last_gathered.keys()),
            "gathered_count": sum(len(v) for v in self.last_gathered.values()),
            "selected_count": len(self.last_selected),
            "top_scores": [f"{it.score:.2f}" for it in self.last_selected[:3]],
            "max_tokens": self.max_tokens,
        }
