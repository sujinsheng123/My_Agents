from abc import ABC, abstractmethod
from typing import Any


class BaseMemory(ABC):
    """记忆类型基类。"""

    @abstractmethod
    def add(self, content: str, metadata: dict | None = None) -> str:
        ...

    @abstractmethod
    def search(self, query: str, k: int = 5, **kwargs) -> list[dict]:
        ...

    @abstractmethod
    def delete(self, memory_id: str) -> bool:
        ...

    @abstractmethod
    def clear(self) -> None:
        ...

    def add_unit(self, unit: Any) -> str:
        """子类可覆盖以支持 InfoUnit 直接存储。"""
        return self.add(unit.content)
