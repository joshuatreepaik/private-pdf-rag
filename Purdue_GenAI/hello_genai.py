"""Smoke test: confirm the GenAI endpoint and API key work before running the app."""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://genai.rcac.purdue.edu/api"),
    api_key=os.getenv("GENAI_API_KEY"),
)

resp = client.chat.completions.create(
    model=os.getenv("LLM_MODEL", "llama3.1:latest"),
    messages=[{"role": "user", "content": "Reply with just: OK"}],
)
print(resp.choices[0].message.content)
