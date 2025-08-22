import os, requests

API_KEY = os.environ["OPENAI_API_KEY"]
URL = "https://api.openai.com/v1/responses"

headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

data = {
    "model": "gpt-5-mini",
    "input": "One sentence summary about The Effel Tower."
    # optional: "max_output_tokens": 32
}

resp = requests.post(URL, headers=headers, json=data)
print("Status:", resp.status_code)
print("Raw response:", resp.text)

out = resp.json()
print("Output text:", out.get("output_text"))