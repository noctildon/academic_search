from dotenv import load_dotenv
import os
import requests

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")


def check_openrouter_key():
    url = "https://openrouter.ai/api/v1/auth/key"
    # url = "https://openrouter.ai/api/v1/key" # alternative endpoint

    headers = {
        "Authorization": f"Bearer {API_KEY}",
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


if __name__ == "__main__":
    result = check_openrouter_key()
    print(result)