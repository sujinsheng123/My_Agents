import time
from tools.base import Tool
from memory.manager import MemoryManager
from memory.info_unit import InfoUnit


class MemoryTool(Tool):
    """记忆工具 — 仅限记忆系统使用 InfoUnit。remember / recall / forget。"""

    name = "memory"
    description = (
        "长期记忆管理：remember 记住、recall 检索、get 按ID精确获取、forget 删除。"
        "感知记忆(perceptual)适合存原始观测: 日志、对话快照、API记录等，"
        "recall 用关键词搜索，get 用 ID 精确取回。"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["remember", "recall", "get", "forget"],
                "description": "操作类型: remember=记住, recall=检索, get=按ID获取, forget=删除",
            },
            "content": {
                "type": "string",
                "description": "要记住的内容（remember 时必填）",
            },
            "query": {
                "type": "string",
                "description": "语义检索关键词（recall 时必填）",
            },
            "memory_id": {
                "type": "string",
                "description": "要删除的记忆 ID（forget 时必填）",
            },
            "memory_type": {
                "type": "string",
                "enum": ["working", "episodic", "semantic", "perceptual"],
                "description": "记忆类型，默认 episodic",
            },
            "user_name": {
                "type": "string",
                "description": "用户名，用于隔离不同用户的记忆。Agent 会自动填入当前用户名。",
            },
            "importance": {
                "type": "number",
                "description": "重要性 0.0~1.0，默认自动评估",
            },
            "k": {
                "type": "integer",
                "description": "检索返回数，默认 5",
            },
        },
        "required": ["action"],
    }

    def __init__(self, manager: MemoryManager | None = None):
        self.memory = manager or MemoryManager()

    def execute(self, **kwargs) -> str:
        action = kwargs.get("action", "recall")
        mem_type = kwargs.get("memory_type", "episodic")
        user_name = kwargs.get("user_name", "system")

        if action == "remember":
            return self._do_remember(kwargs, mem_type, user_name)
        elif action == "recall":
            return self._do_recall(kwargs, mem_type, user_name)
        elif action == "get":
            return self._do_get(kwargs)
        elif action == "forget":
            return self._do_forget(kwargs, mem_type)
        return f"未知操作: {action}"

    def _do_remember(self, args: dict, mem_type: str, user_name: str) -> str:
        content = args.get("content", "")
        if not content.strip():
            return "内容不能为空。"
        importance = args.get("importance")
        mid = self.memory.remember(
            content, memory_type=mem_type,
            user_name=user_name, importance=importance,
        )
        imp = importance or InfoUnit.estimate_importance(content)
        return f"已记住 [{mid[:8]}] (重要性={imp:.2f}, 用户={user_name}): {content[:120]}"

    def _do_recall(self, args: dict, mem_type: str, user_name: str) -> str:
        query = args.get("query", "")
        if not query.strip():
            return "搜索内容不能为空。"
        results = self.memory.recall(
            query, memory_type=mem_type,
            k=args.get("k", 5), user_name=user_name,
        )
        if not results:
            return f"用户 {user_name} 没有找到相关记忆。"
        lines = [f"用户 {user_name} 的记忆（共 {len(results)} 条）:"]
        for su in results:
            lines.append(su.summary())
        return "\n".join(lines)

    def _do_get(self, args: dict) -> str:
        mid = args.get("memory_id", "")
        if not mid:
            return "请提供记忆 ID。"
        # 尝试从感知记忆获取（其他类型暂不支持 get）
        unit = self.memory.perceptual.get(mid)
        if unit is None:
            return f"未找到记忆 {mid[:8]}"
        return (
            f"记忆 [{unit.id[:8]}]\n"
            f"  用户: {unit.user_name}\n"
            f"  类型: {unit.memory_type}\n"
            f"  重要性: {unit.importance:.2f}\n"
            f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(unit.created_at))}\n"
            f"  内容: {unit.content}"
        )

    def _do_forget(self, args: dict, mem_type: str) -> str:
        mid = args.get("memory_id", "")
        if not mid:
            return "请提供要删除的记忆 ID。"
        ok = self.memory.forget(mid, memory_type=mem_type)
        return f"已{'删除' if ok else '尝试删除'}记忆 {mid[:8]}"
