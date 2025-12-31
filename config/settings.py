"""Environment validation and settings."""

import os
from typing import Dict, Any
from dotenv import load_dotenv
from agno.utils.log import log_info
from check_keys import validate_all_keys, print_validation_results


def validate_environment() -> None:
    """Validate API keys and environment setup."""
    load_dotenv()

    validation_results: Dict[str, Any] = validate_all_keys()
    print_validation_results(validation_results)

    # Check for critical failures
    if not validation_results["openrouter"]["ok"]:
        raise ValueError("OpenRouter API key is invalid or not set. Please check your .env file.")

    if not validation_results["github"]["ok"]:
        raise ValueError("GITHUB_TOKEN is not set. Please check your .env file.")

    log_info("✓ API key validation complete")
