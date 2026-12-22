#!/usr/bin/env python3
"""Мини-клиент LLM для демо Langfuse.

Два бэкенда:
  - mock  : возвращает детерминированный ответ без внешних вызовов (по умолчанию,
            позволяет потыкать Langfuse без API-ключей и трат);
  - yandex: реальный вызов Yandex AI Studio Responses API (нужны YC_API_KEY,
            YC_FOLDER_ID, YC_MODEL).

Возвращает объект Generation с текстом, приблизительным учётом токенов и
замерами задержки — эти данные кладутся в spans/generations Langfuse.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

YC_API_URL = "https://ai.api.cloud.yandex.net/v1/responses"
EXIT_WORDS = {"exit", "quit", "выход"}

# Небольшая "база знаний" для демо-сценариев: дают осмысленный вывод.
_KNOWLEDGE = {
    "langfuse": (
        "Langfuse — это open-source платформа LLM-обсервабильности (MIT, self-hosted). "
        "Она хранит и визуализирует трейсы, собирает спаны и генерации, считает токены "
        "и задержки, управляет датасетами и запускает оценку качества ответов."
    ),
    "trace": (
        "Трейс — это запись одного пользовательского запроса целиком: от входа до ответа. "
        "Внутри него живут спаны (шаги пайплайна), генерации (вызовы LLM) и события. "
        "Каждый трейс объединяет latency, usage и метаданные в единую картинку."
    ),
    "трейс": (
        "Трейс в трассировке LLM — это сквозная запись одного запроса от пользователя "
        "до ответа: спаны шагов, генерации модели, токены и задержки. В Langfuse трейс "
        "виден как дерево, где видно, сколько токенов и времени ушло на каждый шаг."
    ),
}


def approx_tokens(text: str) -> int:
    """Грубая оценка количества токенов (для mock-бэкенда)."""
    return max(1, len(text or "") // 4)


@dataclass
class Generation:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    ttft_s: float = 0.0
    finish_reason: str = "stop"
    api_error: bool = False

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class MockLLM:
    """Детерминированный фейковый LLM: работает офлайн, чтобы потыкать Langfuse."""

    provider = "mock"
    model_name = "mock-llm/demo"

    def generate(self, prompt: str, temperature: float = 0.7) -> Generation:
        start = time.perf_counter()
        time.sleep(0.25)  # имитация вычислительной задержки

        # Отвечаем знанием из "базы" для демо-вопросов, иначе — простой ответ.
        prompt_low = (prompt or "").lower()
        reply = None
        for key, value in _KNOWLEDGE.items():
            if key in prompt_low:
                reply = value
                break
        if reply is None:
            reply = (
                "Mock-ответ на запрос: «{}». Подключи бэкенд Yandex (--backend yandex), "
                "чтобы получить реальный текст и точный учёт токенов.".format(prompt[:80])
            )

        end = time.perf_counter()
        return Generation(
            text=reply.strip(),
            input_tokens=approx_tokens(prompt),
            output_tokens=approx_tokens(reply),
            latency_s=round(end - start, 4),
            ttft_s=round(0.05, 4),
        )


class YandexLLM:
    """Реальный вызов Yandex AI Studio Responses API (по образцу utils/agents-chat)."""

    provider = "yandex"
    model_name = os.environ.get("YC_MODEL", "deepseek-v4.1-flash/latest")

    def __init__(self):
        self.api_key = os.environ.get("YC_API_KEY", "")
        self.folder_id = os.environ.get("YC_FOLDER_ID", "")
        self.instructions = os.environ.get("YC_INSTRUCTIONS", "")

    def generate(self, prompt: str, temperature: float = 0.0) -> Generation:
        if not self.api_key or not self.folder_id:
            raise RuntimeError(
                "Для бэкенда yandex задай YC_API_KEY и YC_FOLDER_ID в .env"
            )
        start = time.perf_counter()
        body = {
            "model": "gpt://{}/{}".format(self.folder_id, self.model_name),
            "temperature": temperature,
            "instructions": self.instructions,
            "input": prompt,
            "max_output_tokens": 4096,
            "store": True,
            "truncation": "disabled",
        }
        request = urllib.request.Request(
            YC_API_URL,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": "Api-Key " + self.api_key,
                "Content-Type": "application/json",
                "OpenAI-Project": self.folder_id,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError("API {}: {}".format(exc.code, detail)) from exc

        if payload.get("error"):
            raise RuntimeError("Агент вернул ошибку: {}".format(payload.get("error")))

        text = self._extract_text(payload)
        elapsed = time.perf_counter() - start
        usage = payload.get("usage") or {}
        return Generation(
            text=text,
            input_tokens=int(usage.get("input_tokens") or approx_tokens(prompt)),
            output_tokens=int(usage.get("output_tokens") or approx_tokens(text)),
            latency_s=round(elapsed, 4),
            ttft_s=0.0,
        )

    @staticmethod
    def _extract_text(payload: dict) -> str:
        out = payload.get("output_text")
        if out:
            return out.strip()
        parts = []
        for item in payload.get("output") or []:
            if not isinstance(item, dict):
                continue
            for content in item.get("content") or []:
                if isinstance(content, dict) and content.get("text"):
                    parts.append(content["text"])
        return "\n".join(parts).strip()


class LMStudioLLM:
    """Локальный OpenAI-совместимый сервер LM Studio (по умолчанию google/gemma-4-e4b)."""

    provider = "lmstudio"

    def __init__(self):
        self.base_url = os.environ.get("LMSTUDIO_BASE_URL", "http://localhost:1234/v1").rstrip("/")
        self.model_name = os.environ.get("LMSTUDIO_MODEL", "google/gemma-4-e4b")

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        system_prompt: str | None = None,
    ) -> Generation:
        start = time.perf_counter()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        body = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )

        chunks: list[str] = []
        reasoning_chunks: list[str] = []
        ttft_s = 0.0
        finish_reason = "stop"
        usage: dict = {}

        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except ValueError:
                        continue
                    if event.get("usage"):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta_obj = choice.get("delta") or {}
                    delta = delta_obj.get("content")
                    r_delta = delta_obj.get("reasoning_content") or delta_obj.get("reasoning")
                    if delta:
                        if not chunks and not reasoning_chunks:
                            ttft_s = time.perf_counter() - start
                        chunks.append(delta)
                    elif r_delta:
                        if not chunks and not reasoning_chunks:
                            ttft_s = time.perf_counter() - start
                        reasoning_chunks.append(r_delta)
        except Exception as exc:
            elapsed = time.perf_counter() - start
            return Generation(
                text=f"API error: {exc}",
                input_tokens=approx_tokens(prompt),
                output_tokens=0,
                latency_s=round(elapsed, 4),
                ttft_s=0.0,
                finish_reason="error",
                api_error=True,
            )

        elapsed = time.perf_counter() - start
        text = "".join(chunks).strip()
        if not text and reasoning_chunks and finish_reason == "length":
            text = ""  # Модель не успела выйти из фазы рассуждений (reasoning) до лимита max_tokens
        return Generation(
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or approx_tokens(prompt)),
            output_tokens=int(usage.get("completion_tokens") or approx_tokens(text)),
            latency_s=round(elapsed, 4),
            ttft_s=round(ttft_s or elapsed, 4),
            finish_reason=finish_reason,
            api_error=False,
        )


def make_llm(backend: str = "mock") -> MockLLM | YandexLLM | LMStudioLLM:
    if backend == "yandex":
        return YandexLLM()
    if backend == "lmstudio":
        return LMStudioLLM()
    return MockLLM()