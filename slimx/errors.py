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


class ProviderResponseError(ProviderError):
    """An incomplete provider response, with retained output and explicit terminal evidence.

    A recognized terminal provider record can confirm a failed request ended. EOF or an
    error-shaped data frame without that provider's terminal contract does not. Neither
    permits treating partial text/tool calls as a completed result. This error is deliberately
    outside the automatic transient retry policy.
    """

    def __init__(self, message: str, *, partial_result: "Result", termination_confirmed: bool):
        super().__init__(message)
        self.partial_result = partial_result
        self.termination_confirmed = termination_confirmed


class RequestCancelled(ProviderError):
    """An interrupted request. Only a provider acknowledgement confirms a dispatched stop."""

    def __init__(self, *, dispatched: bool = True, termination_confirmed: bool = False):
        self.termination_confirmed = dispatched and termination_confirmed
        super().__init__("Model request cancelled. Provider acknowledged the stop." if self.termination_confirmed
                         else "Model request cancelled; provider execution outcome is unknown (termination unconfirmed)." if dispatched
                         else "Model request cancelled before dispatch.")
        self.provider_execution_started = dispatched
        self.provider_execution_completed = False
        self.partial_result: Optional["Result"] = None

    def retain_completed(self, result: "Result") -> None:
        """Keep the last completed attempt when cancellation prevents a subsequent send."""
        self.provider_execution_started = True
        self.provider_execution_completed = True
        self.partial_result = result
