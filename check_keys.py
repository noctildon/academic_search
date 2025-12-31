from dotenv import load_dotenv
import os
import requests
from typing import Dict, Any

load_dotenv()


def check_openrouter_key() -> Dict[str, Any]:
    """Validate OpenRouter API key by making an actual API call."""
    api_key: str | None = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        return {
            "ok": False,
            "error": "OPENROUTER_API_KEY is not set",
        }

    url = "https://openrouter.ai/api/v1/auth/key"
    headers = {
        "Authorization": f"Bearer {api_key}",
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)

        if response.status_code == 200:
            data = response.json()["data"]
            return {
                "ok": True,
                "label": data.get("label"),
                "usage": data.get("usage"),
                "limit": data.get("limit"),
                "is_free_tier": data.get("is_free_tier"),
            }
        else:
            return {
                "ok": False,
                "status_code": response.status_code,
                "error": response.text,
            }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
        }


def check_github_token() -> Dict[str, Any]:
    """Check if GitHub token is set."""
    github_token: str | None = os.getenv("GITHUB_TOKEN")

    if not github_token:
        return {
            "ok": False,
            "error": "GITHUB_TOKEN is not set",
        }

    return {
        "ok": True,
        "message": "GITHUB_TOKEN is set",
    }


def check_semantic_scholar_key() -> Dict[str, Any]:
    """Check if Semantic Scholar API key is set."""
    ss_key: str | None = os.getenv("SEMANTIC_SCHOLAR_API_KEY")

    if not ss_key:
        return {
            "ok": False,
            "warning": "SEMANTIC_SCHOLAR_API_KEY is not set - rate limits will be lower",
        }

    return {
        "ok": True,
        "message": "SEMANTIC_SCHOLAR_API_KEY is set",
    }


def validate_all_keys() -> Dict[str, Dict[str, Any]]:
    """Validate all required and optional API keys.

    Returns:
        Dictionary with validation results for each key
    """
    results: Dict[str, Dict[str, Any]] = {
        "openrouter": check_openrouter_key(),
        "github": check_github_token(),
        "semantic_scholar": check_semantic_scholar_key(),
    }

    return results


def print_validation_results(results: Dict[str, Dict[str, Any]]) -> None:
    """Pretty print validation results."""
    print("\n" + "="*60)
    print("API KEY VALIDATION")
    print("="*60)

    # OpenRouter (critical)
    openrouter: Dict[str, Any] = results["openrouter"]
    if openrouter["ok"]:
        print(f"✓ OpenRouter API key valid: {openrouter.get('label', 'Unknown')}")
        if openrouter.get("usage") is not None and openrouter.get("limit") is not None:
            usage_pct = (openrouter["usage"] / openrouter["limit"]) * 100 if openrouter["limit"] > 0 else 0
            print(f"  Usage: ${openrouter['usage']:.2f} / ${openrouter['limit']:.2f} ({usage_pct:.1f}%)")
            if usage_pct > 80:
                print(f"  ⚠ Warning: Usage is at {usage_pct:.1f}% of limit!")
    else:
        print(f"✗ OpenRouter API key invalid: {openrouter.get('error', 'Unknown error')}")

    # GitHub token (critical for chat model)
    github: Dict[str, Any] = results["github"]
    if github["ok"]:
        print(f"✓ {github['message']}")
    else:
        print(f"✗ {github['error']}")

    # Semantic Scholar (optional)
    ss: Dict[str, Any] = results["semantic_scholar"]
    if ss["ok"]:
        print(f"✓ {ss['message']}")
    else:
        print(f"⚠ {ss.get('warning', ss.get('error'))}")

    print("="*60 + "\n")


if __name__ == "__main__":
    results = validate_all_keys()
    print_validation_results(results)

    # Exit with error if critical keys are missing
    if not results["openrouter"]["ok"] or not results["github"]["ok"]:
        print("❌ Critical API keys are missing or invalid!")
        exit(1)
    else:
        print("✅ All critical API keys are valid!")