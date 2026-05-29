"""SimpleAgents GUI — Gradio 聊天界面。零前端代码，流式输出。

启动: uv run python -m gui.gradio_app
浏览器: http://localhost:8091
"""

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr

from agents.simple_agent import SimpleAgent
from tools.registry import ToolRegistry
from tools.builtin.memory_tool import MemoryTool
from tools.builtin.rag_tool import RAGTool
from tools.builtin.note_tool import NoteTool
from tools.builtin.search_tool import SearchTool
from tools.builtin.terminal_tool import TerminalTool
import core.config as cfg


# ===== 全局 =====

_registry: ToolRegistry | None = None
_rag_tool: RAGTool | None = None


def _get_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
        for factory in [MemoryTool, RAGTool, NoteTool, SearchTool, TerminalTool]:
            try:
                _registry.register(factory())
            except Exception:
                pass
    return _registry


def _get_rag() -> RAGTool:
    global _rag_tool
    if _rag_tool is None:
        _rag_tool = RAGTool()
    return _rag_tool


# ===== 聊天核心 =====

_last_user = "system"


def chat(message: str, history: list, user_name: str, gssc_on: bool):
    """流式聊天。检测到用户切换时自动清空聊天记录。"""
    global _last_user

    if not message.strip():
        yield history
        return

    history = list(history or [])

    # 用户切换 → 先保存旧历史，再清空聊天界面
    if user_name != _last_user:
        old_agent = _make_agent(_last_user)
        if old_agent.history:
            threading.Thread(
                target=_save_bg, args=(old_agent, list(old_agent.history)), daemon=True
            ).start()
        _last_user = user_name
        history = []  # 清空界面

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": "💭 *思考中...*"})
    yield history

    try:
        agent = _make_agent(user_name)

        # 同步 agent 状态
        if agent.user_name != user_name:
            agent.clear_history()
            agent.user_name = user_name
            if agent._gssc:
                agent._gssc.user_name = user_name
            agent.load_history()

        # GSSC
        if gssc_on and not agent.pipeline_enabled:
            agent.enable_pipeline()
        elif not gssc_on and agent.pipeline_enabled:
            agent.disable_pipeline()

        steps = []
        final = ""
        for ev in agent.run_stream(message):
            t = ev.get("type", "")
            if t == "status":
                steps.append(f"⚙️ [{ev.get('tag', '')}] {ev.get('content', '')}")
            elif t == "thinking":
                steps.append(f"💭 {ev.get('content', '')}")
            elif t == "tool_call":
                steps.append(f"🔧 调用 `{ev.get('tool', '')}({ev.get('args', '')})`")
            elif t == "tool_result":
                c = (ev.get("content", "") or "")[:200].replace("\n", " ")
                steps.append(f"📋 返回: {c}")
            elif t == "done":
                final = ev.get("content", "")
                break
            elif t == "user":
                pass

            # 实时更新：显示所有中间步骤
            display = "\n\n".join(steps) if steps else "💭 *思考中...*"
            history[-1]["content"] = display
            yield history

        # 最终答案
        if steps:
            # 保留步骤在答案前作为可折叠内容
            history[-1]["content"] = f"<details><summary>思考过程 ({len(steps)} 步)</summary>\n\n" + "\n\n".join(steps) + "\n\n</details>\n\n" + final
        else:
            history[-1]["content"] = final or "(未生成回答)"
        yield history

    except Exception as e:
        import traceback
        err = traceback.format_exc()
        history[-1]["content"] = f"❌ **错误**: {e}\n```\n{err[:500]}\n```"
        yield history


def _make_agent(user_name: str) -> SimpleAgent:
    """每次创建新的 Agent（不缓存），保证 user_name 正确。"""
    return SimpleAgent(
        registry=_get_registry(),
        name="SimpleAgent",
        system_prompt=(
            "你是 SimpleAgent。工具: rag(文档检索), search(搜索), memory(记忆), "
            "note(笔记), terminal(文件浏览)。\n"
            "优先级: 专业知识→rag先查, 实时信息→search, 常识→直接答。\n"
            "用户提到偏好、事实、重要信息时，主动调 memory(action='remember') 记住。\n"
            "对话开始时先调 memory(action='recall') 回忆相关上下文。"
        ),
        user_name=user_name,
        verbose=False,
    )


def _save_bg(agent, old_history):
    """后台保存历史。"""
    try:
        orig = agent.history
        agent.history = old_history
        agent.save_history()
        agent.history = orig
    except Exception:
        pass


# ===== 上传 =====

def upload_file(file_obj):
    """上传文件 → RAG 摄入。兼容 Gradio 6.x 多种返回格式。"""
    if file_obj is None:
        return "请选择文件"
    # Gradio 6.x 可能返回路径(str)、临时文件对象、或路径列表
    if isinstance(file_obj, list):
        file_obj = file_obj[0]
    if isinstance(file_obj, str):
        path = Path(file_obj)
    else:
        path = Path(file_obj.name)
    if not path.exists():
        return f"文件不存在: {path}"
    cfg.RAG_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dst = cfg.RAG_DOCS_DIR / path.name
    dst.write_bytes(path.read_bytes())
    try:
        return _get_rag().execute(action="ingest", file=dst.name)
    except Exception as e:
        return f"摄入失败: {e}"


# ===== 导出 =====

def _do_export(user_name: str = "system"):
    """导出记忆 → 返回文件路径供下载。"""
    import json, time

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
            if eps: export["memories"]["episodic"] = eps
        except Exception as e: export["memories"]["episodic_error"] = str(e)

        try:
            percs = mm.perceptual.get_all(user_name=None if is_admin else user_name, limit=200)
            if percs: export["memories"]["perceptual"] = [u.to_payload() for u in percs]
        except Exception as e: export["memories"]["perceptual_error"] = str(e)

        try:
            from memory.storage.history_store import HistoryStore
            store = HistoryStore()
            for u in store.list_users() if is_admin else [user_name]:
                row = store.load(u)
                if row:
                    export["history"][u] = {"summary": row.get("summary", ""), "message_count": row.get("message_count", 0)}
        except Exception as e: export["history_error"] = str(e)
    except Exception as e:
        export["error"] = str(e)

    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"memory_{user_name}_{ts}.json"
    fpath = cfg.DATA_DIR / fname
    fpath.write_text(json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(fpath)


# ===== 用户切换 =====

def switch_user(old_name: str, new_name: str, history: list):
    """保存旧用户历史，清空界面，加载新用户。"""
    if not new_name.strip() or new_name == old_name:
        return history, old_name, f"用户未变更: {old_name}"
    # 保存旧用户
    if old_name:
        old_agent = _make_agent(old_name)
        if old_agent.history:
            old_agent.save_history()
    # 加载新用户
    new_agent = _make_agent(new_name)
    new_agent.clear_history()
    new_agent.load_history()
    #
    return [], new_name, f"已切换: {old_name} → {new_name}"


# ===== UI =====

def create_ui():
    with gr.Blocks(title="SimpleAgents") as app:
        gr.Markdown("# SimpleAgents — 终端 Agent 界面")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 用户")
                with gr.Row():
                    user_name = gr.Textbox(value="system", label="", placeholder="输入用户名", scale=3)
                    switch_btn = gr.Button("确定", scale=1, size="sm")
                switch_msg = gr.Markdown("")
                current_user = gr.State(value="system")

                gr.Markdown("### 设置")
                gssc_toggle = gr.Checkbox(value=False, label="GSSC 管线")

                gr.Markdown("### 文件")
                upload_btn = gr.File(
                    label="上传到 RAG",
                    file_types=[".txt", ".md", ".pdf", ".py", ".json", ".csv"],
                )
                upload_result = gr.Textbox(label="结果", lines=2)
                upload_btn.upload(upload_file, upload_btn, upload_result)

                export_btn = gr.Button("导出记忆")
                export_dl = gr.DownloadButton("下载导出文件", visible=False)

            with gr.Column(scale=4):
                chatbot = gr.Chatbot(label="对话", height=600, render_markdown=True)
                msg = gr.Textbox(
                    placeholder="输入消息, Enter 发送...",
                    show_label=False,
                )

        # ---- 事件绑定 ----

        # 用户切换
        switch_btn.click(
            fn=switch_user,
            inputs=[current_user, user_name, chatbot],
            outputs=[chatbot, current_user, switch_msg],
        )

        # 导出：直接触发浏览器下载
        export_btn.click(
            fn=lambda uname: _do_export(uname),
            inputs=[user_name],
            outputs=[export_dl],
        )

        # 聊天 + 发送后清空输入框
        msg.submit(
            fn=chat,
            inputs=[msg, chatbot, user_name, gssc_toggle],
            outputs=[chatbot],
        ).then(fn=lambda: "", outputs=[msg])

    return app


# ===== 入口 =====

def main():
    cfg.RAG_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    app = create_ui()
    app.queue(default_concurrency_limit=1)
    app.launch(
        server_name="0.0.0.0", server_port=8091, share=False,
    )


if __name__ == "__main__":
    main()
