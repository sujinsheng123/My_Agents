"""Compress — 压缩上下文：超 token 限制时截断低分 PipelineItem。"""

from context.pipeline_item import PipelineItem


class Compressor:
    """上下文压缩器 — 输入格式化文本 + PipelineItem 列表，超限时按 score 截断。"""

    def __init__(self, max_tokens: int = 4000):
        self.max_tokens = max_tokens

    def compress(self, context: str, items: list[PipelineItem] | None = None) -> str:
        estimated = self._estimate_tokens(context)
        if estimated <= self.max_tokens:
            return context

        # 超限：从低分到高分逐条移除
        if items:
            sorted_items = sorted(items, key=lambda x: x.score)
            while self._estimate_tokens(context) > self.max_tokens and sorted_items:
                removed = sorted_items.pop(0)
                # 从上下文中移除该条内容
                context = context.replace(removed.content[:300], "", 1)

        return context

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        chinese = sum(1 for c in text if "一" <= c <= "鿿")
        other = len(text) - chinese
        return chinese + other // 4
