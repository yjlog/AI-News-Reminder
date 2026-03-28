from abc import ABC, abstractmethod


class AIProviderError(Exception):
    pass


class AIProvider(ABC):
    @abstractmethod
    def complete(self, prompt: str, system: str | None = None) -> str: ...

    @abstractmethod
    def estimate_tokens(self, text: str) -> int: ...

    @abstractmethod
    def get_model_context_window(self) -> int: ...

    def max_input_tokens(self) -> int:
        return int(0.6 * self.get_model_context_window())
