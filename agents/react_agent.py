import json
from core.agent import Agent
from core.llm import LLM
from core.message import Message
from tools.registry import ToolRegistry


DEFAULT_SYSTEM_PROMPT = (
    "你是一个智能助手，可以使用工具来完成任务。"
    "当需要获取信息或执行操作时，请调用合适的工具。"
    "工具返回结果后，基于结果给出清晰、准确的回答。"
    "不要编造工具返回之外的信息。"
)


class ReActAgent(Agent):
    """ReAct Agent — 对话历史 + Thought-Action-Observation 工具调用循环。"""

    def __init__(
        self,
        registry: ToolRegistry,
        name: str = "ReActAgent",
        system_prompt: str = "",
        max_turns: int = 8,
    ):
        super().__init__(name)
        self.registry = registry
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.max_turns = max_turns
        self.llm = LLM()

    def run(self, user_input: str) -> str:
        self.add_message(Message.user(user_input))
        messages = [{"role": "system", "content": self.system_prompt}]
        messages += [m.to_dict() for m in self.history]
        tools = self.registry.get_openai_schemas()

        for _ in range(self.max_turns):
            resp = self.llm.chat(messages, tools=tools if tools else None)
            choice = resp.choices[0]

            if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
                # 记录助手的 tool_calls 消息
                assistant_msg = choice.message.model_dump()
                messages.append(assistant_msg)
                self.add_message(Message(
                    role="assistant",
                    content="",
                    tool_calls=assistant_msg.get("tool_calls"),
                ))

                for tc in choice.message.tool_calls:
                    tool = self.registry.get(tc.function.name)
                    if tool:
                        try:
                            args = json.loads(tc.function.arguments)
                            result = tool.execute(**args)
                        except Exception as e:
                            result = f"工具执行失败: {e}"
                    else:
                        result = f"未找到工具: {tc.function.name}"

                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                    messages.append(tool_msg)
                    self.add_message(Message.tool(result, tc.id))
            else:
                content = choice.message.content or ""
                self.add_message(Message.assistant(content))
                return content

        return "已达到最大工具调用轮数，请简化你的问题。"
