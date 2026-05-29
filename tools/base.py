from abc import ABC, abstractmethod


class Tool(ABC):
    """工具基类。子类需定义 name, description, parameters_schema, execute。"""

    name: str = ""
    description: str = ""
    parameters_schema: dict = {"type": "object", "properties": {}, "required": []}

    @abstractmethod
    def execute(self, **kwargs) -> str:
        ...

    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }
