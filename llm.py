from functools import lru_cache

from groq import Groq

from config import settings


@lru_cache(maxsize=1)
def get_client():
    return Groq(api_key=settings.groq_api_key, timeout=60, max_retries=3)


def complete(system_prompt, user_prompt, temperature=0.0, expect_json=False):
    request = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    if expect_json:
        request["response_format"] = {"type": "json_object"}
    response = get_client().chat.completions.create(**request)
    return response.choices[0].message.content or ""
