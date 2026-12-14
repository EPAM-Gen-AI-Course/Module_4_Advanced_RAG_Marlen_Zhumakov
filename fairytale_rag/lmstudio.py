import os

import httpx


class LMStudioClient:
    def __init__(self, http: httpx.Client):
        self.http = http
        self.url = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
        token = os.getenv("LM_STUDIO_API_TOKEN")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def post(self, endpoint: str, model: str, payload: dict) -> dict:
        try:
            response = self.http.post(
                f"{self.url}/{endpoint}", headers=self.headers, json={"model": model, **payload}
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            raise RuntimeError(f"LM Studio вернул HTTP {status}. Проверь модель {model}.") from error
        except httpx.TimeoutException as error:
            raise RuntimeError(f"LM Studio не успел ответить через модель {model}.") from error
        except httpx.RequestError as error:
            raise RuntimeError(f"Не удалось подключиться к LM Studio по адресу {self.url}.") from error
        try:
            return response.json()
        except ValueError as error:
            raise RuntimeError("LM Studio вернул ответ в неверном формате.") from error

    def complete(self, messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int = 350) -> str:
        model = os.getenv("LM_STUDIO_CHAT_MODEL", "aldar-chat")
        result = self.post(
            "chat/completions",
            model,
            {"messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": False},
        )
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("LM Studio вернул результат без ответа чат-модели.") from error
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LM Studio вернул пустой ответ чат-модели.")
        return content.strip()
