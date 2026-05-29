from abc import ABC, abstractmethod
from core.message import Message


class Agent(ABC):
    """Agent 基类。"""

    def __init__(self, name: str = "Agent"):
        self.name = name
        self.history: list[Message] = []

    @abstractmethod
    def run(self, user_input: str) -> str:
        ...

    def add_message(self, msg: Message) -> None:
        self.history.append(msg)

    def clear_history(self) -> None:
        self.history.clear()
