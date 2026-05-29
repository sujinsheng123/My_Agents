"""SimpleAgents GUI — Textual 终端界面，复刻 Claude Code CLI 视觉风格。

布局：
  ┌─ 顶部信息区 ──────────────────────────┐
  │  标题 / 工具 / 用户状态 / 快捷键        │
  ├─ 中间内容区 (ScrollView) ──────────────┤
  │  对话日志，颜色区分事件类型             │
  ├─ 底部输入区 (固定) ────────────────────┤
  │  [输入框] Enter 发送                   │
  └────────────────────────────────────────┘

依赖: textual >= 0.50
启动: uv run python -m gui.textual_app
"""

import sys
import asyncio
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from textual.app import App, ComposeResult
from textual.widgets import Static, Input, RichLog
from textual.containers import Container
from textual.binding import Binding
from textual.css.query import NoMatches

# ---- 业务模块（可选，导入失败不影响 UI 渲染） ----

_agent = None
_registry = None


def _get_agent():
    global _agent, _registry
    if _agent is None:
        from agents.simple_agent import SimpleAgent
        from tools.registry import ToolRegistry
        from tools.builtin.memory_tool import MemoryTool
        from tools.builtin.rag_tool import RAGTool
        from tools.builtin.note_tool import NoteTool
        from tools.builtin.search_tool import SearchTool
        from tools.builtin.terminal_tool import TerminalTool
        import core.config as cfg

        cfg.RAG_DOCS_DIR.mkdir(parents=True, exist_ok=True)
        cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)

        reg = ToolRegistry()
        for factory in [MemoryTool, RAGTool, NoteTool, SearchTool, TerminalTool]:
            try:
                reg.register(factory())
            except Exception:
                pass
        _registry = reg
        _agent = SimpleAgent(
            registry=reg,
            name="SimpleAgent",
            system_prompt=(
                "你是 SimpleAgent。工具: rag(文档检索), search(搜索), memory(记忆), "
                "note(笔记), terminal(文件浏览)。\n"
                "优先级: 专业知识→rag 先查, 实时信息→search, 常识→直接答。"
            ),
            user_name="system",
            verbose=False,
        )
    return _agent


def _get_rag_tool():
    from tools.builtin.rag_tool import RAGTool

    return RAGTool()


# ============================================================
# 自定义控件
# ============================================================


class TopBar(Static):
    """顶部信息区 — 标题 + 工具列表 + 用户状态 + 快捷键。"""

    def compose(self) -> ComposeResult:
        yield Static("", id="topbar-content")

    def on_mount(self) -> None:
        self.refresh_content()

    def refresh_content(self) -> None:
        agent = _get_agent()
        tools = ", ".join(t.name for t in agent.registry.list_tools())
        user = agent.user_name

        lines = [
            f"[bold cyan]SimpleAgents[/bold cyan] — 终端 Agent 界面",
            f"工具: {tools}",
            f"用户: {user} | Ctrl+G 切换GSSC | Ctrl+L 清屏 | Ctrl+Q 退出",
        ]
        self.query_one("#topbar-content", Static).update("\n".join(lines))


class LogArea(RichLog):
    """中间内容区 — 滚动日志，深灰背景，颜色标记事件类型。"""

    def on_mount(self) -> None:
        self.border_title = "对话日志"
        self.write("[bold cyan]SimpleAgents[/bold cyan] 就绪。输入消息开始对话。\n")


class InputBox(Input):
    """底部输入区 — 圆角边框，固定定位。"""

    def on_mount(self) -> None:
        self.border_title = "输入消息, Enter 发送..."


# ============================================================
# 主应用
# ============================================================


class SimpleAgentsApp(App):
    """终端 Agent 交互界面。"""

    CSS = """
    Screen {
        background: #0d0d0d;
    }

    /* ---- 顶部信息区 ---- */
    #topbar {
        dock: top;
        height: 5;
        padding: 1 2;
        background: #141414;
        border-bottom: solid #333;
    }
    #topbar-content {
        color: #e0e0e0;
        text-style: none;
    }

    /* ---- 中间内容区 ---- */
    #log-area {
        height: 1fr;
        background: #1a1a1a;
        border: none;
        padding: 1 2;
        scrollbar-background: #1a1a1a;
        scrollbar-color: #444;
        scrollbar-color-hover: #666;
        scrollbar-size-vertical: 1;
    }
    #log-area:focus {
        border: none;
    }

    /* ---- 底部输入区 ---- */
    #input-container {
        dock: bottom;
        height: 3;
        padding: 0 2;
        background: #1a1a1a;
        border-top: solid #333;
        align: center middle;
    }
    #input-box {
        width: 100%;
        border: solid #4488cc;
        border-title-color: #888;
        border-title-background: #1a1a1a;
        padding: 0 1;
    }
    #input-box:focus {
        border: solid #66aadd;
    }
    """

    BINDINGS = [
        Binding("ctrl+g", "toggle_gssc", "切换 GSSC", show=True),
        Binding("ctrl+l", "clear_log", "清屏", show=True),
        Binding("ctrl+q", "quit_app", "退出", show=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._gssc_on = False
        self._running = False
        self._event_queue: asyncio.Queue = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None

    # ===== Compose =====

    def compose(self) -> ComposeResult:
        yield TopBar(id="topbar")
        yield LogArea(id="log-area", markup=True, wrap=True, max_lines=3000, auto_scroll=True)
        with Container(id="input-container"):
            yield InputBox(id="input-box")

    def on_mount(self) -> None:
        self.query_one("#input-box", Input).focus()
        self._loop = asyncio.get_running_loop()  # 主线程事件循环，供后台线程用
        # 每 50ms 从队列取事件渲染到 RichLog
        self.set_interval(0.05, self._drain_events)

    # ===== 输入处理 =====

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "input-box":
            return
        msg = event.value.strip()
        if not msg:
            return
        event.input.value = ""

        # 斜杠命令
        if msg.startswith("/"):
            self._handle_command(msg)
            return

        self._send_message(msg)

    def _handle_command(self, cmd: str) -> None:
        log = self.query_one("#log-area", RichLog)
        parts = cmd.split(maxsplit=1)
        action = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if action == "/user" and arg:
            self._switch_user(arg)
        elif action == "/gssc":
            self.action_toggle_gssc()
        elif action == "/clear":
            self.action_clear_log()
        elif action == "/quit":
            self.action_quit_app()
        elif action == "/upload" and arg:
            self._do_upload(arg)
        elif action == "/export":
            self._do_export(arg or "system")
        else:
            log.write(f"[red]未知命令: {cmd}[/red]")

    # ===== 消息发送 (agent 集成) =====

    def _send_message(self, msg: str) -> None:
        if self._running:
            return
        self._running = True

        log = self.query_one("#log-area", RichLog)
        log.write(f"\n[bold dim]You >[/bold dim] {msg}")
        log.refresh()  # 强制刷新显示

        agent = _get_agent()
        if self._gssc_on and not agent.pipeline_enabled:
            agent.enable_pipeline()
        elif not self._gssc_on and agent.pipeline_enabled:
            agent.disable_pipeline()

        # 后台线程跑 agent，事件写入 asyncio.Queue
        threading.Thread(target=self._run_in_thread, args=(msg,), daemon=True).start()

    def _run_in_thread(self, msg: str) -> None:
        """在后台线程运行 run_stream，事件入队。"""
        agent = _get_agent()
        loop = self._loop
        if loop is None:
            return
        try:
            for ev in agent.run_stream(msg):
                loop.call_soon_threadsafe(self._event_queue.put_nowait, ev)
        except Exception as e:
            loop.call_soon_threadsafe(
                self._event_queue.put_nowait,
                {"type": "error", "content": str(e)},
            )
        loop.call_soon_threadsafe(self._event_queue.put_nowait, {"type": "_done"})

    def _drain_events(self) -> None:
        """定时器回调：从队列取事件写入 RichLog（主线程，无需 call_from_thread）。"""
        log = self.query_one("#log-area", RichLog)
        # 先收集所有待处理事件
        events = []
        while not self._event_queue.empty():
            try:
                events.append(self._event_queue.get_nowait())
            except asyncio.QueueEmpty:
                break

        # 逐个处理事件
        for ev in events:
            t = ev.get("type", "")

            if t == "user":
                pass

            elif t == "status":
                log.write(f"  [dim][{ev.get('tag', '')}][/dim] {ev.get('content', '')}")

            elif t == "thinking":
                log.write(f"  [bold yellow][思考][/bold yellow] {ev.get('content', '')}")

            elif t == "tool_call":
                log.write(f"  [bold blue][调用][/bold blue] {ev.get('tool', '')}({ev.get('args', '')})")

            elif t == "tool_result":
                content = (ev.get("content", "") or "")[:200].replace("\n", " ")
                log.write(f"  [bold green][返回][/bold green] {content}")

            elif t == "done":
                log.write(f"\n[bold white]Agent >[/bold white] {ev.get('content', '')}\n")

            elif t == "error":
                log.write(f"  [bold red][错误][/bold red] {ev.get('content', '')}")

            elif t == "_done":
                self._running = False

        # 所有事件处理完后刷新一次
        if events:
            log.refresh()

    # ===== 用户切换 =====

    def _switch_user(self, new_name: str) -> None:
        agent = _get_agent()
        log = self.query_one("#log-area", RichLog)
        old_name = agent.user_name

        # 后台保存旧历史
        old_history = list(agent.history) if agent.history else []
        if old_history:
            import threading

            def save_bg():
                try:
                    orig = agent.history
                    agent.history = old_history
                    agent.save_history()
                    agent.history = orig
                except Exception:
                    pass

            threading.Thread(target=save_bg, daemon=True).start()

        agent.clear_history()
        agent.user_name = new_name
        if agent._gssc:
            agent._gssc.user_name = new_name
        agent.load_history()

        # 刷新顶栏 + 日志
        self.query_one("#topbar", TopBar).refresh_content()
        log.write(f"[bold purple][切换][/bold purple] {old_name} → [bold white]{new_name}[/bold white]")

    # ===== 文件操作 =====

    def _do_upload(self, path: str) -> None:
        log = self.query_one("#log-area", RichLog)
        log.write(f"\n[dim][上传][/dim] {Path(path).name} ...")
        try:
            result = _get_rag_tool().execute(action="ingest", file=path)
            log.write(f"  [bold green][结果][/bold green] {result}")
        except Exception as e:
            log.write(f"  [bold red][失败][/bold red] {e}")

    def _do_export(self, user_name: str) -> None:
        import json, time

        log = self.query_one("#log-area", RichLog)
        is_admin = user_name == "system"
        export = {"user_name": user_name, "memories": {}, "history": {}}

        try:
            from memory.manager import MemoryManager

            mm = MemoryManager()
            try:
                pts, _ = mm.episodic.qdrant.client.scroll(collection_name="episodic_memory", limit=1000)
                eps = []
                for p in pts:
                    pl = p.payload or {}
                    if is_admin or pl.get("user_name", "") == user_name:
                        eps.append({"id": p.id, **pl})
                if eps:
                    export["memories"]["episodic"] = eps
            except Exception as e:
                export["memories"]["episodic_error"] = str(e)

            try:
                percs = mm.perceptual.get_all(user_name=None if is_admin else user_name, limit=200)
                if percs:
                    export["memories"]["perceptual"] = [u.to_payload() for u in percs]
            except Exception as e:
                export["memories"]["perceptual_error"] = str(e)

            try:
                from memory.storage.history_store import HistoryStore

                store = HistoryStore()
                for u in store.list_users() if is_admin else [user_name]:
                    row = store.load(u)
                    if row:
                        export["history"][u] = {
                            "summary": row.get("summary", ""),
                            "message_count": row.get("message_count", 0),
                        }
            except Exception as e:
                export["history_error"] = str(e)
        except Exception as e:
            export["error"] = str(e)

        import core.config as cfg

        cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        fpath = cfg.DATA_DIR / f"memory_{user_name}_{ts}.json"
        fpath.write_text(json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")
        log.write(f"  [bold green][导出][/bold green] → {fpath}")

    # ===== 快捷键动作 =====

    def action_toggle_gssc(self) -> None:
        """Ctrl+G: 切换 GSSC 状态。"""
        self._gssc_on = not self._gssc_on
        state = "ON" if self._gssc_on else "OFF"
        log = self.query_one("#log-area", RichLog)
        log.write(f"[bold purple][管线][/bold purple] GSSC: [bold white]{state}[/bold white]")

    def action_clear_log(self) -> None:
        """Ctrl+L: 清空对话日志。"""
        self.query_one("#log-area", RichLog).clear()

    def action_quit_app(self) -> None:
        """Ctrl+Q: 优雅退出。"""
        self.exit()


# ============================================================
# 入口
# ============================================================


def main() -> None:
    app = SimpleAgentsApp()
    app.run()


if __name__ == "__main__":
    main()
