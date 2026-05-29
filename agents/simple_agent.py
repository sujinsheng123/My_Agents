import json
from core.agent import Agent
from core.llm import LLM
from core.message import Message
from tools.registry import ToolRegistry


class SimpleAgent(Agent):
    """SimpleAgent — 对话 + 工具调用 + GSSC 上下文增强 + 默认记忆调用。"""

    def __init__(
        self,
        registry: ToolRegistry,
        name: str = "SimpleAgent",
        system_prompt: str = "",
        user_name: str = "system",
        max_turns: int = 5,
        verbose: bool = True,
    ):
        super().__init__(name)
        self.registry = registry
        self.system_prompt = system_prompt or "你是一个有帮助的智能助手。"
        self.user_name = user_name
        self.max_turns = max_turns
        self.verbose = verbose

        self.llm = LLM()
        self._gssc = None  # 延迟加载 GSSCPipeline

    def _log(self, tag: str, msg: str) -> None:
        if self.verbose:
            print(f"  [{tag}] {msg}")

    # ==================== GSSC 管线 ====================

    def enable_pipeline(self) -> None:
        from context import GSSCPipeline
        self._gssc = GSSCPipeline(user_name=self.user_name)

    def disable_pipeline(self) -> None:
        self._gssc = None

    @property
    def pipeline_enabled(self) -> bool:
        return self._gssc is not None

    # ==================== 核心方法 ====================

    def run(self, user_input: str) -> str:
        self.add_message(Message.user(user_input))

        # ---- GSSC: Gather → Select → Structure → Compress ----
        gssc_context = ""
        if self._gssc:
            self._log("GSSC", "汇集多源信息...")
            history_dicts = [m.to_dict() for m in self.history[-10:]]
            gssc_context = self._gssc.run(user_input, history_dicts)
            if gssc_context:
                self._log("GSSC", "上下文增强已就绪")

        # ---- 默认记忆调用 ----
        if not gssc_context:
            # 无 GSSC 时，自动做一次 memory recall 获取上下文
            memory_context = self._auto_recall(user_input)
            if memory_context:
                gssc_context = memory_context

        # ---- 构建 messages ----
        messages = self._build_messages(user_input, gssc_context)
        tools = self.registry.get_openai_schemas()

        for _ in range(self.max_turns):
            resp = self.llm.chat(messages, tools=tools if tools else None)
            choice = resp.choices[0]
            finish = choice.finish_reason
            msg = choice.message

            # 工具调用
            if finish == "tool_calls" and msg.tool_calls:
                self._log("工具", f"LLM 决定调用 {len(msg.tool_calls)} 个工具")

                assistant_dump = msg.model_dump()
                messages.append(assistant_dump)
                self.add_message(Message(
                    role="assistant", content="",
                    tool_calls=assistant_dump.get("tool_calls"),
                ))

                for tc in msg.tool_calls:
                    tool_name = tc.function.name
                    try:
                        tool_args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    args_short = ", ".join(
                        f"{k}='{str(v)[:50]}'" for k, v in tool_args.items()
                    )
                    self._log("调用", f"{tool_name}({args_short})")

                    tool = self.registry.get(tool_name)
                    if tool:
                        # memory 工具自动注入 user_name
                        if tool_name == "memory" and "user_name" not in tool_args:
                            tool_args["user_name"] = self.user_name
                        try:
                            result = tool.execute(**tool_args)
                        except Exception as e:
                            result = f"工具执行异常: {e}"
                    else:
                        result = f"未找到工具: {tool_name}"

                    result_preview = result[:120].replace("\n", " ")
                    self._log("返回", f"{result_preview}...")

                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                    messages.append(tool_msg)
                    self.add_message(Message.tool(result, tc.id))

            # 最终回复
            elif msg.content:
                content = msg.content
                self.add_message(Message.assistant(content))
                return content
            else:
                content = msg.content or "(模型未返回内容)"
                self.add_message(Message.assistant(content))
                return content

        return "(已达到最大工具调用轮数)"

    # ==================== 流式生成器（供 GUI 使用）====================

    def run_stream(self, user_input: str):
        """流式执行，yield 事件 dict。前端通过 SSE 实时渲染中间步骤。"""
        self.add_message(Message.user(user_input))
        yield {"type": "user", "content": user_input}

        # GSSC
        gssc_context = ""
        if self._gssc:
            yield {"type": "status", "tag": "GSSC", "content": "汇集多源信息..."}
            history_dicts = [m.to_dict() for m in self.history[-10:]]
            gssc_context = self._gssc.run(user_input, history_dicts)
            if gssc_context:
                yield {"type": "status", "tag": "GSSC", "content": "上下文增强已就绪"}

        # 默认记忆
        if not gssc_context:
            memory_context = self._auto_recall(user_input)
            if memory_context:
                gssc_context = memory_context
                yield {"type": "status", "tag": "记忆", "content": "自动检索到相关记忆"}

        messages = self._build_messages(user_input, gssc_context)
        tools = self.registry.get_openai_schemas()

        for turn in range(self.max_turns):
            resp = self.llm.chat(messages, tools=tools if tools else None)
            choice = resp.choices[0]
            finish = choice.finish_reason
            msg = choice.message

            if finish == "tool_calls" and msg.tool_calls:
                tool_count = len(msg.tool_calls)
                yield {"type": "thinking", "content": f"LLM 决定调用 {tool_count} 个工具"}

                assistant_dump = msg.model_dump()
                messages.append(assistant_dump)
                self.add_message(Message(
                    role="assistant", content="",
                    tool_calls=assistant_dump.get("tool_calls"),
                ))

                for tc in msg.tool_calls:
                    tool_name = tc.function.name
                    try:
                        tool_args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    args_short = ", ".join(
                        f"{k}='{str(v)[:50]}'" for k, v in tool_args.items()
                    )
                    yield {"type": "tool_call", "tool": tool_name, "args": args_short}

                    tool = self.registry.get(tool_name)
                    if tool:
                        if tool_name == "memory" and "user_name" not in tool_args:
                            tool_args["user_name"] = self.user_name
                        try:
                            result = tool.execute(**tool_args)
                        except Exception as e:
                            result = f"工具执行异常: {e}"
                    else:
                        result = f"未找到工具: {tool_name}"

                    yield {"type": "tool_result", "tool": tool_name, "content": result[:300]}

                    tool_msg = {
                        "role": "tool", "tool_call_id": tc.id, "content": result,
                    }
                    messages.append(tool_msg)
                    self.add_message(Message.tool(result, tc.id))
            else:
                content = msg.content or "(模型未返回内容)"
                self.add_message(Message.assistant(content))
                yield {"type": "done", "content": content}
                return

        yield {"type": "done", "content": "(已达到最大工具调用轮数)"}

    # ==================== 内部方法 ====================

    def _auto_recall(self, user_input: str) -> str:
        """自动调用记忆系统检索相关上下文（返回 ScoredUnit 列表）。"""
        try:
            from memory.manager import MemoryManager
            memory = MemoryManager()
            results = memory.recall_all(user_input, self.user_name, k=3)
            if not results:
                return ""
            lines = ["[自动记忆检索]", f"用户 {self.user_name} 的相关记忆:"]
            for su in results:
                # results 是 list[ScoredUnit]，直接访问属性
                lines.append(f"- [weight={su.weight:.3f}] {su.content[:200]}")
            self._log("记忆", f"自动检索到 {len(results)} 条相关记忆")
            return "\n".join(lines)
        except Exception as e:
            self._log("记忆", f"自动检索跳过: {e}")
            return ""

    # ==================== 历史持久化 ====================

    def save_history(self) -> str:
        """LLM 压缩当前对话历史 → 存入 SQLite。返回摘要文本。"""
        if not self.history:
            return ""
        summary = self._summarize_history()
        from memory.storage.history_store import HistoryStore
        store = HistoryStore()
        store.save(self.user_name, summary, self.history)
        self._log("保存", f"用户 {self.user_name} 的历史已压缩存储 ({len(self.history)} 条消息)")
        return summary

    def load_history(self) -> bool:
        """从 SQLite 加载用户历史 → 恢复对话上下文。返回是否加载到数据。"""
        from memory.storage.history_store import HistoryStore
        store = HistoryStore()
        data = store.load(self.user_name)
        if not data or not data.get("messages"):
            return False

        msgs = data["messages"]
        summary = data.get("summary", "")
        count = data.get("message_count", len(msgs))

        # 注入摘要作为第一条 system 消息
        if summary:
            self.history.append(Message.system(
                f"[历史对话摘要 - 用户 {self.user_name}]\n{summary}\n---\n"
                f"以下是上次对话的摘要，你可以参考这些上下文。"
            ))
        # 恢复原始消息
        for m in msgs:
            self.history.append(m)

        self._log("加载", f"用户 {self.user_name} 的历史已恢复 ({count} 条消息)")
        return True

    def _summarize_history(self) -> str:
        """调用 LLM 压缩对话历史为简短摘要。"""
        if not self.history:
            return ""
        # 取最近 30 条，构建摘要请求
        recent = self.history[-30:]
        conversation = "\n".join(
            f"[{m.role}]: {m.content[:300]}" for m in recent if m.content
        )
        try:
            resp = self.llm.chat(
                messages=[
                    {"role": "system", "content": (
                        "你是一个对话摘要器。请将以下对话压缩为 3-5 句话的简短摘要，"
                        "只包含关键信息：用户说了什么偏好/事实/需求，你给了什么重要回答。"
                        "不要编造，只提取对话中实际提到的内容。"
                    )},
                    {"role": "user", "content": f"请摘要以下对话：\n\n{conversation}"},
                ],
                temperature=0.2,
            )
            return resp.choices[0].message.content or "(对话摘要)"
        except Exception:
            return "(摘要生成失败)"

    def _build_messages(self, user_input: str, gssc_context: str = "") -> list[dict]:
        """构建发给 LLM 的 messages 列表。"""
        system = self.system_prompt

        # 文件导入意图检测
        hint = _detect_file_import(user_input)
        if hint:
            system += "\n\n" + hint

        # 知识类问题检测：引导先用 RAG
        hint = _detect_knowledge_question(user_input)
        if hint:
            system += "\n\n" + hint

        # GSSC / 记忆上下文注入
        if gssc_context:
            system += (
                "\n\n[系统自动检索的上下文，请参考这些信息回答用户问题]\n"
                + gssc_context
                + "\n---\n如果以上上下文与用户问题无关，可忽略。"
            )

        messages = [{"role": "system", "content": system}]
        messages += [m.to_dict() for m in self.history]
        return messages


# ==================== 文件导入意图检测 ====================

_FILE_IMPORT_PATTERNS = [
    "导入", "上传", "读取", "加载", "读一下", "帮我读",
    "import", "upload", "load", "read",
]


def _detect_file_import(user_input: str) -> str:
    """检测用户是否在请求文件导入，返回强提示文本。"""
    import re
    lowered = user_input.lower()
    if not any(p in lowered for p in _FILE_IMPORT_PATTERNS):
        return ""

    filenames = re.findall(r"[\w一-鿿\-\+]+\.(?:pdf|txt|md|py|json|csv|docx?|pptx?)", user_input)
    if not filenames:
        return ""

    filename = filenames[0]
    return (
        f"!!! 重要系统指令 !!! "
        f"用户想要导入文件 '{filename}'。"
        f"你必须立即调用 rag 工具，参数为 action='ingest', file='{filename}'。"
        f"不要询问、不要建议替代方案、不要说没有导入功能。"
        f"直接调用 rag(action='ingest', file='{filename}')。"
    )


# ==================== 知识类问题检测 ====================

_KNOWLEDGE_PATTERNS = [
    "什么是", "解释", "原理", "概念", "定义", "含义",
    "如何实现", "如何设计", "怎么做", "为什么", "原因",
    "区别", "对比", "优缺点", "特点",
    "架构", "设计模式", "算法", "协议", "标准",
    "理论", "方法论", "框架",
    "简介", "概述", "总结", "归纳",
    "告诉我关于", "介绍一下", "请说明",
]


def _detect_knowledge_question(user_input: str) -> str:
    """检测知识类问题，引导 LLM 优先用 RAG 而非 search。"""
    if any(p in user_input for p in _KNOWLEDGE_PATTERNS):
        return (
            "!!! 工具选择提示 !!! "
            "用户问的是专业知识/概念类问题。你应该先用 rag(action='query', question='...') 查知识库。"
            "如果 RAG 返回了结果，直接基于结果回答，不要再调 search。"
            "只有当 RAG 返回'没有找到相关文档'时，才考虑用 search 搜索互联网。"
        )
    return ""
