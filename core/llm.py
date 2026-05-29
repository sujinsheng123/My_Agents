from openai import OpenAI

from core.config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL_ID


class LLM:
    """LLM 客户端 — OpenAI 协议，支持 DeepSeek / MiMo 等。"""

    def __init__(self, model: str | None = None):
        self.client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
        self.model = model or LLM_MODEL_ID

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.7,
    ):
        kwargs = dict(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        if tools:
            kwargs["tools"] = tools
        return self.client.chat.completions.create(**kwargs)
