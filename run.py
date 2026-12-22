#!/usr/bin/env python3
"""CLI для запуска демо-сценариев обсервабильности Langfuse.

Примеры:
  python run.py all                       # запустить все сценарии (mock-LLM)
  python run.py generation --session s-1 # один сценарий в заданной сессии
  python run.py agent --backend yandex    # агент с реальным Yandex LLM

После запуска открой ссылки на трейсы в UI http://localhost:3000.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from langfuse import Langfuse  # noqa: E402

import demos  # noqa: E402
from llm import make_llm  # noqa: E402

SCENARIOS = ["generation", "chain", "agent", "scoring", "dashboards", "dataset", "all"]


def build_client() -> Langfuse:
    host = os.environ.get("LANGFUSE_HOST", "http://localhost:3000")
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "")
    if not public_key or not secret_key:
        print(
            "Задай LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY в .env"
            " (см. .env.example и compose.env)",
            file=sys.stderr,
        )
        sys.exit(1)
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=host,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Демо обсервабильности Langfuse. Сценарии: "
        + ", ".join(SCENARIOS)
    )
    parser.add_argument(
        "scenario",
        nargs="?",
        default="all",
        choices=SCENARIOS,
        help="Каких сценариев запустить (default: all)",
    )
    parser.add_argument("--session", default=None, help="session_id для трейсов")
    parser.add_argument(
        "--backend",
        choices=["mock", "yandex"],
        default="mock",
        help="LLM-бэкенд: mock (по умолчанию) или реальный Yandex",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Свой вопрос для сценария generation",
    )
    args = parser.parse_args()

    langfuse = build_client()
    llm = make_llm(args.backend)

    print("Langfuse: {}".format(os.environ.get("LANGFUSE_HOST", "http://localhost:3000")))
    print("Backend : {} ({})".format(llm.provider, llm.model_name))
    print("Сценарий: {}\n".format(args.scenario))

    results = demos.run_demo(langfuse, llm, args.scenario, session_id=args.session)

    # Дожидаемся отправки всех событий в Langfuse (flush очереди).
    langfuse.flush()
    langfuse.join()

    if not results:
        print("\nНичего не отправлено. См. ошибки выше.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())