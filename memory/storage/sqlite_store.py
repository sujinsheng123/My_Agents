import sqlite3
import json
import os


class SqliteStore:
    """SQLite 本地存储 — 用于轻量级笔记、工作记忆等。"""

    def __init__(self, db_path: str = "data/agent.db"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS notes (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS kv_store (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
        """)
        self.conn.commit()

    # ---- Notes ----

    def add_note(self, note_id: str, title: str, content: str, tags: list[str] | None = None) -> None:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT OR REPLACE INTO notes (id, title, content, tags, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, COALESCE((SELECT created_at FROM notes WHERE id=?), ?), ?)",
            (note_id, title, content, json.dumps(tags or []), note_id, now, now),
        )
        self.conn.commit()

    def get_note(self, note_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone()
        if row:
            d = dict(row)
            d["tags"] = json.loads(d["tags"])
            return d
        return None

    def search_notes(self, keyword: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM notes WHERE title LIKE ? OR content LIKE ?",
            (f"%{keyword}%", f"%{keyword}%"),
        ).fetchall()
        results = []
        for row in rows:
            d = dict(row)
            d["tags"] = json.loads(d["tags"])
            results.append(d)
        return results

    def delete_note(self, note_id: str) -> None:
        self.conn.execute("DELETE FROM notes WHERE id=?", (note_id,))
        self.conn.commit()

    def list_notes(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM notes ORDER BY updated_at DESC").fetchall()
        results = []
        for row in rows:
            d = dict(row)
            d["tags"] = json.loads(d["tags"])
            results.append(d)
        return results

    # ---- KV ----

    def put(self, key: str, value: str) -> None:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT OR REPLACE INTO kv_store (key, value, updated_at) VALUES (?, ?, ?)",
            (key, value, now),
        )
        self.conn.commit()

    def get(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM kv_store WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def delete_kv(self, key: str) -> None:
        self.conn.execute("DELETE FROM kv_store WHERE key=?", (key,))
        self.conn.commit()

    def list_keys(self, prefix: str = "", limit: int = 50) -> list[str]:
        """列出匹配前缀的 key，按更新时间倒序。"""
        rows = self.conn.execute(
            "SELECT key FROM kv_store WHERE key LIKE ? ORDER BY updated_at DESC LIMIT ?",
            (f"{prefix}%", limit),
        ).fetchall()
        return [r["key"] for r in rows]
