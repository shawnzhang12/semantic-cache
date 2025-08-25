import time, requests
from .settings import OPENAI_API_KEY, OPENAI_MODEL, OPENAI_MAX_RETRIES, OPENAI_BACKOFF_BASE, OPENAI_BACKOFF_MAX

def call_openai(prompt: str) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set in the api container")

    org = None
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    if org:
        headers["OpenAI-Organization"] = org

    is_responses = OPENAI_MODEL.startswith("gpt-5")
    url = "https://api.openai.com/v1/responses" if is_responses else "https://api.openai.com/v1/chat/completions"
    payload = (
        { "model": OPENAI_MODEL, "input": prompt }
        if is_responses
        else { "model": OPENAI_MODEL, "messages": [{"role": "user", "content": prompt}] }
    )

    for attempt in range(OPENAI_MAX_RETRIES):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=45)
            if resp.status_code == 429:
                ra = resp.headers.get("retry-after")
                sleep = float(ra) if ra else (OPENAI_BACKOFF_BASE * (2 ** attempt))
                time.sleep(min(OPENAI_BACKOFF_MAX, sleep)); continue

            resp.raise_for_status()
            data = resp.json()

            if is_responses:
                out = data.get("output_text")
                if not out:
                    parts = []
                    for item in data.get("output", []):
                        for c in item.get("content", []):
                            if c.get("type") == "output_text":
                                parts.append(c.get("text", ""))
                    out = "".join(parts).strip()
                if not out:
                    raise RuntimeError("Unexpected Responses payload")
                return out
            else:
                return data["choices"][0]["message"]["content"]

        except requests.RequestException as e:
            if attempt < OPENAI_MAX_RETRIES - 1:
                time.sleep(min(OPENAI_BACKOFF_MAX, OPENAI_BACKOFF_BASE * (2 ** attempt)))
                continue
            raise RuntimeError(f"OpenAI request failed: {getattr(e.response, 'status_code', '?')} {getattr(e.response, 'text', str(e))}")
        except Exception as e:
            if attempt < OPENAI_MAX_RETRIES - 1:
                time.sleep(min(OPENAI_BACKOFF_MAX, OPENAI_BACKOFF_BASE * (2 ** attempt)))
                continue
            raise