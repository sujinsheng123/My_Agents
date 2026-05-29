"""HistoryStore — 用户对话历史 SQLite 持久化。按 user_name 存取，支持 LLM 摘要压缩。"""

import json
import sqlite3
import os
from datetime import datetime, timezone
from core.message import Message


class HistoryStore:
    """对话历史存储 — 每个用户一条记录，含 LLM 摘要 + 原始 JSON。"""

    def __init__(self, db_path: str = "data/history.db"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_table()

    def _init_table(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS user_history (
                user_name TEXT PRIMARY KEY,
                summary TEXT NOT NULL DEFAULT '',
                raw_json TEXT NOT NULL DEFAULT '[]',
                message_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
        """)
        self.conn.commit()

    # === 写入 ===

    def save(self, user_name: str, summary: str, messages: list[Message]) -> None:
        """保存用户历史：摘要 + 原始消息 JSON。"""
        raw = json.dumps([m.to_dict() for m in messages], ensure_ascii=False)
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT OR REPLACE INTO user_history (user_name, summary, raw_json, message_count, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_name, summary, raw, len(messages), now),
        )
        self.conn.commit()

    def save_summary_only(self, user_name: str, summary: str) -> None:
        """仅更新摘要（保留原有消息）。"""
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "UPDATE user_history SET summary = ?, updated_at = ? WHERE user_name = ?",
            (summary, now, user_name),
        )
        self.conn.commit()

    # === 读取 ===

    def load(self, user_name: str) -> dict | None:
        """读取用户历史，返回 {summary, messages, message_count, updated_at}。"""
        row = self.conn.execute(
            "SELECT * FROM user_history WHERE user_name = ?", (user_name,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            raw = json.loads(d["raw_json"])
            d["messages"] = [Message(**m) for m in raw]
        except (json.JSONDecodeError, TypeError):
            d["messages"] = []
        return d

    def get_summary(self, user_name: str) -> str:
        """只读摘要，不反序列化消息。"""
        row = self.conn.execute(
            "SELECT summary FROM user_history WHERE user_name = ?", (user_name,)
        ).fetchone()
        return row["summary"] if row else ""

    # === 删除 ===

    def delete(self, user_name: str) -> None:
        self.conn.execute("DELETE FROM user_history WHERE user_name = ?", (user_name,))
        self.conn.commit()

    def list_users(self) -> list[str]:
        rows = self.conn.execute("SELECT user_name FROM user_history ORDER BY updated_at DESC").fetchall()
        return [r["user_name"] for r in rows]
