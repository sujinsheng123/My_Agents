"""SimpleAgents — 自建 Agent 框架入口。"""

import os
import core.config as cfg
from agents.simple_agent import SimpleAgent
from tools.registry import ToolRegistry
from tools.builtin.memory_tool import MemoryTool
from tools.builtin.rag_tool import RAGTool
from tools.builtin.note_tool import NoteTool
from tools.builtin.search_tool import SearchTool
from tools.builtin.terminal_tool import TerminalTool


def ensure_dirs():
    """确保关键目录存在。"""
    for d in [cfg.RAG_DOCS_DIR, cfg.CONTEXT_DIR, cfg.DATA_DIR]:
        os.makedirs(d, exist_ok=True)
    readme = cfg.RAG_DOCS_DIR / "README.txt"
    if not readme.exists():
        readme.write_text(
            "此目录用于存放 RAG 检索的文档。\n"
            "支持格式: .txt .md .py .json .csv .pdf 等\n"
            "使用时只需输入文件名即可，无需完整路径。\n",
            encoding="utf-8",
        )


def build_agent(user_name: str = "system") -> SimpleAgent:
    registry = ToolRegistry()

    for factory, name in [
        (MemoryTool, "MemoryTool"),
        (RAGTool, "RAGTool"),
        (NoteTool, "NoteTool"),
        (SearchTool, "SearchTool"),
        (TerminalTool, "TerminalTool"),
    ]:
        try:
            registry.register(factory())
            print(f"  [OK] {name}")
        except Exception as e:
            print(f"  [SKIP] {name}: {e}")

    system_prompt = (
        "你是 SimpleAgent，一个具备工具调用和记忆能力的智能助手。\n\n"
        "核心工具：\n"
        "- rag: 导入文件 + 文档检索问答\n"
        "- search: 博查互联网搜索\n"
        "- memory: 管理长期记忆（remember 记住 / recall 检索 / forget 删除）\n"
        "- note: 笔记管理\n\n"
        "工具使用优先级（重要！）：\n"
        "- 专业知识/概念解释/学术问题 → 先用 rag(action='query') 查知识库，查到就直接用，不要再调 search\n"
        "- RAG 无结果或用户要最新资讯/实时新闻/今天发生的事 → 再用 search\n"
        "- 常识性问题、简单问答 → 直接回答，无需工具\n\n"
        "行为准则：\n"
        "- 系统已自动检索了相关记忆和上下文，请优先参考这些信息\n"
        "- 用户在对话中提到的偏好、背景、重要信息，请主动调用 memory(action='remember') 记住\n"
        "- 用户提到导入/上传/读取文件时，直接调用 rag(action='ingest', file='文件名')\n"
        "- 工具返回的结果是回答的唯一依据，不要编造"
    )

    return SimpleAgent(
        registry=registry,
        name="SimpleAgent",
        system_prompt=system_prompt,
        user_name=user_name,
        verbose=True,
    )


def main():
    ensure_dirs()

    print("=" * 50)
    print("SimpleAgents — 自建 Agent 框架")
    print(f"  RAG 文档目录: {cfg.RAG_DOCS_DIR}")
    print("=" * 50)

    # 用户名：可从环境变量或命令行参数设置
    user_name = os.getenv("AGENT_USER_NAME", "system")
    print(f"当前用户: {user_name}")
    print("注册工具中...")

    agent = build_agent(user_name=user_name)

    # 启动时尝试加载当前用户的历史
    if agent.load_history():
        print(f"  已恢复用户 {user_name} 的历史对话")

    print(f"\n{agent.name} 就绪。")
    print("命令: /clear 清空 | /quit 退出 | /pipeline 切换 GSSC | /user <name> 切换 | /users 列出用户\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input == "/quit":
            break
        if user_input == "/clear":
            agent.clear_history()
            print("历史已清空。\n")
            continue
        if user_input == "/pipeline":
            if agent.pipeline_enabled:
                agent.disable_pipeline()
                print("GSSC 上下文管线: 已关闭\n")
            else:
                agent.enable_pipeline()
                print("GSSC 上下文管线: 已开启 (Gather → Select → Structure → Compress)\n")
            continue
        if user_input == "/users":
            from memory.storage.history_store import HistoryStore
            users = HistoryStore().list_users()
            if users:
                print(f"已保存的用户: {', '.join(users)}\n")
            else:
                print("暂无已保存的用户历史。\n")
            continue
        if user_input.startswith("/user "):
            new_name = user_input[6:].strip()
            if new_name and new_name != agent.user_name:
                # 1. 保存当前用户历史（LLM 压缩 → SQLite）
                old_name = agent.user_name
                if agent.history:
                    summary = agent.save_history()
                    short = summary[:80].replace("\n", " ")
                    print(f"  已保存用户 {old_name} 的历史: {short}...")
                # 2. 清空并切换
                agent.clear_history()
                agent.user_name = new_name
                if agent._gssc:
                    agent._gssc.user_name = new_name
                # 3. 加载新用户历史
                found = agent.load_history()
                if found:
                    print(f"已切换用户: {old_name} → {new_name}（历史已恢复）\n")
                else:
                    print(f"已切换用户: {old_name} → {new_name}（新用户，无历史记录）\n")
            continue

        response = agent.run(user_input)
        print(f"\nAgent > {response}\n")


if __name__ == "__main__":
    main()
