"""LLM model configurations."""

import os
from agno.models.azure import AzureAIFoundry
from agno.models.openrouter import OpenRouter


def get_chat_llm() -> AzureAIFoundry:
    """Get the main chat model (GitHub Models)."""
    return AzureAIFoundry(
        id="mistral-ai/mistral-medium-2505",
        api_key=os.getenv("GITHUB_TOKEN"),
        azure_endpoint="https://models.github.ai/inference"
    )


def get_search_model() -> OpenRouter:
    """Get the search model for tool execution (OpenRouter)."""
    return OpenRouter(
        id=os.getenv("SEARCH_MODEL_ID", "openai/gpt-4o-mini"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        max_tokens=16000,  # Increased to handle large search results
    )


def get_synthesis_model() -> OpenRouter:
    """Get the synthesis model for analysis (OpenRouter)."""
    return OpenRouter(
        id=os.getenv("SYNTHESIS_MODEL_ID", "openai/gpt-4o"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )
