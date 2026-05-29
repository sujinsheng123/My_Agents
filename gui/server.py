"""SimpleAgents GUI — FastAPI + SSE 流式 + 文件上传 + 记忆导出。"""

import json
import os
import sys
import threading
from pathlib import Path

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import StreamingResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

import core.config as cfg
from agents.simple_agent import SimpleAgent
from tools.registry import ToolRegistry
from tools.builtin.memory_tool import MemoryTool
from tools.builtin.rag_tool import RAGTool
from tools.builtin.note_tool import NoteTool
from tools.builtin.search_tool import SearchTool
from tools.builtin.terminal_tool import TerminalTool
from memory.info_unit import InfoUnit
from memory.storage.history_store import HistoryStore

# ==================== App ====================

app = FastAPI(title="SimpleAgents", docs_url=None, redoc_url=None)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ==================== 构建 Agent ====================

def _build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    for factory in [MemoryTool, RAGTool, NoteTool, SearchTool, TerminalTool]:
        try:
            reg.register(factory())
        except Exception:
            pass
    return reg


_agent: SimpleAgent | None = None
_rag_tool: RAGTool | None = None


def get_agent() -> SimpleAgent:
    global _agent
    if _agent is None:
        reg = _build_registry()
        _agent = SimpleAgent(
            registry=reg,
            name="SimpleAgent",
            system_prompt=(
                "你是 SimpleAgent，一个具备工具调用和记忆能力的智能助手。\n"
                "工具: rag(文档检索), search(互联网搜索), memory(记忆), note(笔记), terminal(文件浏览)。\n"
                "优先级: 专业知识→rag 先查, 实时信息→search, 常识→直接答。\n"
                "用户要求导入文件→rag(action='ingest', file='文件名')。"
            ),
            user_name="system",
            verbose=False,
        )
    return _agent


def get_rag_tool() -> RAGTool:
    global _rag_tool
    if _rag_tool is None:
        _rag_tool = RAGTool()
    return _rag_tool


# ==================== 路由 ====================

@app.get("/")
async def index():
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/status")
async def status():
    agent = get_agent()
    return {
        "user_name": agent.user_name,
        "pipeline": agent.pipeline_enabled,
        "tools": [t.name for t in agent.registry.list_tools()],
    }


def _save_in_bg(agent: SimpleAgent, history: list):
    """后台线程：LLM 压缩并保存历史，不阻塞主流程。"""
    try:
        # 临时替换 history 以调用 save_history
        original = agent.history
        agent.history = history
        agent.save_history()
        agent.history = original
    except Exception:
        pass  # 后台保存失败不影响主流程


# ---- 聊天 (SSE 流式) ----

@app.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    msg = data.get("message", "").strip()
    user_name = data.get("user_name", "system")
    pipeline = data.get("pipeline", False)
    if not msg:
        return StreamingResponse(_sse_error("消息不能为空"), media_type="text/event-stream")

    agent = get_agent()
    switched = False
    if agent.user_name != user_name:
        # save_history 调 LLM 做摘要，1-3 秒。放到后台线程，不阻塞 SSE 流
        old_history = list(agent.history) if agent.history else []
        if old_history:
            threading.Thread(target=lambda: _save_in_bg(agent, old_history), daemon=True).start()
        agent.clear_history()
        agent.user_name = user_name
        if agent._gssc:
            agent._gssc.user_name = user_name
        agent.load_history()
        switched = True

    if pipeline and not agent.pipeline_enabled:
        agent.enable_pipeline()
    elif not pipeline and agent.pipeline_enabled:
        agent.disable_pipeline()

    def stream():
        try:
            if switched:
                yield _sse({"type": "user_switched", "user_name": user_name})
            yield _sse({"type": "status", "tag": "就绪", "content": f"用户: {user_name}"})
            for event in agent.run_stream(msg):
                yield _sse(event)
        except Exception as e:
            yield _sse({"type": "error", "content": str(e)})

    return StreamingResponse(stream(), media_type="text/event-stream")


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _sse_error(msg: str):
    def gen():
        yield _sse({"type": "error", "content": msg})
    return gen()


# ---- 文件上传 ----

@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    cfg.RAG_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    path = cfg.RAG_DOCS_DIR / file.filename
    path.write_bytes(await file.read())
    # 自动 RAG 摄入
    try:
        result = get_rag_tool().execute(action="ingest", file=file.filename)
    except Exception as e:
        result = f"摄入失败: {e}"
    return {"status": "ok", "file": file.filename, "result": result}


# ---- 记忆导出 ----

@app.get("/api/export/{user_name}")
async def export_memory(user_name: str):
    """导出用户记忆。system 可导出全部，其他用户只导出自己的。"""
    is_admin = (user_name == "system")
    export = {"user_name": user_name, "is_admin": is_admin, "memories": {}, "history": None}

    try:
        from memory.manager import MemoryManager
        mm = MemoryManager()

        # Episodic (Qdrant)
        try:
            all_ep = mm.episodic.qdrant.client.scroll(
                collection_name="episodic_memory", limit=1000
            )
            eps = []
            for point in all_ep[0]:
                p = point.payload or {}
                if is_admin or p.get("user_name", "") == user_name:
                    eps.append({"id": point.id, **p})
            if eps:
                export["memories"]["episodic"] = eps
        except Exception as e:
            export["memories"]["episodic_error"] = str(e)

        # Semantic (Qdrant)
        try:
            all_sm = mm.semantic.qdrant.client.scroll(
                collection_name="semantic_memory", limit=1000
            )
            sms = []
            for point in all_sm[0]:
                p = point.payload or {}
                if is_admin or p.get("user_name", "") == user_name:
                    sms.append({"id": point.id, **p})
            if sms:
                export["memories"]["semantic"] = sms
        except Exception as e:
            export["memories"]["semantic_error"] = str(e)

        # Perceptual (SQLite)
        try:
            percs = mm.perceptual.get_all(user_name=None if is_admin else user_name, limit=200)
            if percs:
                export["memories"]["perceptual"] = [u.to_payload() for u in percs]
        except Exception as e:
            export["memories"]["perceptual_error"] = str(e)

        # 对话历史 (SQLite)
        try:
            store = HistoryStore()
            if is_admin:
                data = {}
                for u in store.list_users():
                    row = store.load(u)
                    if row:
                        data[u] = {
                            "summary": row.get("summary", ""),
                            "message_count": row.get("message_count", 0),
                            "updated_at": row.get("updated_at", ""),
                        }
                export["history"] = data
            else:
                row = store.load(user_name)
                if row:
                    export["history"] = {
                        user_name: {
                            "summary": row.get("summary", ""),
                            "message_count": row.get("message_count", 0),
                            "updated_at": row.get("updated_at", ""),
                        }
                    }
        except Exception as e:
            export["history_error"] = str(e)

    except Exception as e:
        export["error"] = str(e)

    return export


# ---- 用户管理 ----

@app.get("/api/users")
async def list_users():
    store = HistoryStore()
    return {"users": store.list_users()}


# ==================== 启动 ====================

def main():
    import uvicorn
    cfg.RAG_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"SimpleAgents GUI 启动: http://localhost:8091")
    print(f"RAG 文档目录: {cfg.RAG_DOCS_DIR}")
    uvicorn.run(app, host="0.0.0.0", port=8091, log_level="info")


if __name__ == "__main__":
    main()
