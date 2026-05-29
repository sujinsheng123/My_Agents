"""Structure — 结构化输出：将选中的 PipelineItem 组织为 LLM 可读的 Markdown 上下文。"""

from context.pipeline_item import PipelineItem


class Structurer:
    """结构化器 — 输入 PipelineItem 列表，输出 Markdown 格式的上下文字符串。"""

    def structure(self, items: list[PipelineItem], query: str) -> str:
        if not items:
            return ""

        # 按来源分组
        groups: dict[str, list[PipelineItem]] = {}
        for item in items:
            groups.setdefault(item.source, []).append(item)

        parts = [f"**用户查询**: {query}\n"]
        for src, src_items in groups.items():
            label = src_items[0].display_source if src_items else src
            parts.append(f"### {label}")
            for i, item in enumerate(src_items, 1):
                parts.append(f"{i}. [{item.score:.2f}] {item.content[:300]}")
            parts.append("")

        return "\n".join(parts)
