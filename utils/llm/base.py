MAX_TOKENS_HINT = "The response may have hit the output token limit."


class LLMError(Exception):
    """A model call failed. The message is safe to show to the user."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable
