"""Provider-neutral, dependency-aware LLM context compiler."""
from .compiler import (
    Compiler, ContextItem, Compilation, Decision, BudgetExceeded,
    InvalidContext, estimate_tokens, tiktoken_counter,
)
from .providers import (
    Adapter, AnthropicMessages, OpenAIChat, OpenAIResponses, Shadow, Usage,
    from_mcp_tools, reconcile, shadow,
)

__all__ = [
    "Compiler", "ContextItem", "Compilation", "Decision", "BudgetExceeded",
    "InvalidContext", "estimate_tokens", "tiktoken_counter",
    "Adapter", "AnthropicMessages", "OpenAIChat", "OpenAIResponses", "Shadow", "Usage",
    "from_mcp_tools", "reconcile", "shadow",
]
__version__ = "0.2.0"
