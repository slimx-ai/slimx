from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .types import Result


class SlimXError(Exception): ...
class ProviderError(SlimXError): ...
class ProviderAuthError(ProviderError): ...
class ProviderRateLimitError(ProviderError): ...
class ProviderTimeoutError(ProviderError): ...
class UnsupportedModalityError(ProviderError): ...
class ToolExecutionError(SlimXError): ...
class SchemaError(SlimXError): ...


class RequestCancelled(ProviderError):
    """The request was stopped locally; this is not a provider termination receipt."""

    def __init__(self, *, dispatched: bool = True):
        super().__init__("Model request cancelled; provider execution outcome is unknown (termination unconfirmed)." if dispatched
                         else "Model request cancelled before dispatch.")
        self.provider_execution_started = dispatched
        self.provider_execution_completed = False
        self.partial_result: Optional["Result"] = None

    def retain_completed(self, result: "Result") -> None:
        """Keep the last completed attempt when cancellation prevents a subsequent send."""
        self.provider_execution_started = True
        self.provider_execution_completed = True
        self.partial_result = result
