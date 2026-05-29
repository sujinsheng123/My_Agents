import uuid
from tools.base import Tool
from memory.storage.sqlite_store import SqliteStore


class NoteTool(Tool):
    """笔记工具 — 基于 SQLite 的轻量级笔记管理。"""

    name = "note"
    description = "管理笔记：add 添加、search 搜索、get 获取、delete 删除、list 列出全部。"
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "search", "get", "delete", "list"],
                "description": "操作类型",
            },
            "title": {
                "type": "string",
                "description": "笔记标题（add 时必填）",
            },
            "content": {
                "type": "string",
                "description": "笔记内容（add 时必填）",
            },
            "keyword": {
                "type": "string",
                "description": "搜索关键词（search 时必填）",
            },
            "note_id": {
                "type": "string",
                "description": "笔记 ID（get / delete 时必填）",
            },
            "tags": {
                "type": "string",
                "description": "标签，逗号分隔（add 时可选）",
            },
        },
        "required": ["action"],
    }

    def __init__(self, store: SqliteStore | None = None):
        self.store = store or SqliteStore()

    def execute(self, **kwargs) -> str:
        action = kwargs.get("action", "list")

        if action == "add":
            title = kwargs.get("title", "")
            content = kwargs.get("content", "")
            if not title.strip() or not content.strip():
                return "标题和内容不能为空。"
            tags_str = kwargs.get("tags", "")
            tags = [t.strip() for t in tags_str.split(",") if t.strip()] if tags_str else []
            nid = str(uuid.uuid4())
            self.store.add_note(nid, title, content, tags)
            return f"笔记已添加 [{nid[:8]}]: {title}"

        elif action == "search":
            keyword = kwargs.get("keyword", "")
            if not keyword.strip():
                return "搜索关键词不能为空。"
            notes = self.store.search_notes(keyword)
            if not notes:
                return f"未找到包含 '{keyword}' 的笔记。"
            lines = [f"- [{n['id'][:8]}] {n['title']}" for n in notes]
            return "\n".join(lines)

        elif action == "get":
            nid = kwargs.get("note_id", "")
            if not nid:
                return "请提供笔记 ID。"
            note = self.store.get_note(nid)
            if not note:
                return f"笔记 {nid[:8]} 不存在。"
            return f"标题: {note['title']}\n标签: {note['tags']}\n\n{note['content']}"

        elif action == "delete":
            nid = kwargs.get("note_id", "")
            if not nid:
                return "请提供笔记 ID。"
            self.store.delete_note(nid)
            return f"笔记 {nid[:8]} 已删除。"

        elif action == "list":
            notes = self.store.list_notes()
            if not notes:
                return "暂无笔记。"
            lines = [f"- [{n['id'][:8]}] {n['title']}" for n in notes]
            return "\n".join(lines)

        return f"未知操作: {action}"
