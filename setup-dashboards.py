#!/usr/bin/env python3
"""Создаёт дашборд «LLM Quality Metrics» с виджетами по score'ам demo-сценария.

Использует публичный API Langfuse v3 (unstable-поверхность дашбордов):
  GET/POST /api/public/unstable/dashboard-widgets
  GET/POST /api/public/unstable/dashboards
  POST     /api/public/unstable/dashboards/{dashboardId}/placements

Скрипт идемпотентный: существующие виджеты и дашборд переиспользуются по
имени, недостающие размещения на сетке добавляются.

Перед запуском подними стек (task langfuse-up) и прогони
`.venv/bin/python run.py dashboards`, чтобы появились score'ы.

Запуск: .venv/bin/python setup-dashboards.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

DASHBOARD_NAME = "LLM Quality Metrics"
DASHBOARD_DESCRIPTION = (
    "Метрики качества из demo-сценария `dashboards`: schema validity, "
    "context precision / NDCG@k, faithfulness, tool selection, argument correctness."
)

# score name из demos.py -> конфигурация виджета (view + фильтр по имени score)
WIDGETS = [
    {
        "name": "Schema validity rate",
        "description": "Доля ответов One-Prompt, прошедших проверку JSON-схемы (avg boolean = true-rate).",
        "view": "scores-boolean",
        "score_name": "schema_validity",
    },
    {
        "name": "Context Precision@3",
        "description": "Средний Context Precision@3 по RAG-запросам (0..1).",
        "view": "scores-numeric",
        "score_name": "context_precision",
    },
    {
        "name": "NDCG@3",
        "description": "Средний NDCG@3 по ранжированным фрагментам контекста (0..1).",
        "view": "scores-numeric",
        "score_name": "ndcg_at_k",
    },
    {
        "name": "Faithfulness",
        "description": "Доля утверждений ответа, подтверждённых контекстом (0..1).",
        "view": "scores-numeric",
        "score_name": "faithfulness",
    },
    {
        "name": "Tool selection accuracy",
        "description": "Доля шагов агента с допустимым выбором инструмента (avg boolean = true-rate).",
        "view": "scores-boolean",
        "score_name": "tool_selection_accuracy",
    },
    {
        "name": "Argument correctness",
        "description": "Доля корректных полей аргументов вызова инструмента (0..1).",
        "view": "scores-numeric",
        "score_name": "argument_correctness",
    },
]

GRID_WIDTH = 6
GRID_HEIGHT = 6


def _config() -> tuple:
    host = os.environ.get("LANGFUSE_HOST", "http://localhost:3000").rstrip("/")
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "")
    if not public_key or not secret_key:
        print(
            "Задай LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY в .env (см. .env.example)",
            file=sys.stderr,
        )
        sys.exit(1)
    return host, public_key, secret_key


class Api:
    """Минимальный клиент публичного API Langfuse (Basic auth, без зависимостей)."""

    def __init__(self, host: str, public_key: str, secret_key: str):
        self.base = host + "/api/public"
        token = base64.b64encode(
            "{}:{}".format(public_key, secret_key).encode("utf-8")
        ).decode("ascii")
        self.headers = {
            "Authorization": "Basic " + token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def request(self, method: str, path: str, payload: dict = None) -> dict:
        body = (
            None
            if payload is None
            else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        )
        request = urllib.request.Request(
            self.base + path, data=body, method=method, headers=self.headers
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                "{} {} -> HTTP {}: {}".format(method, path, exc.code, detail)
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError("{} {} -> {}".format(method, path, exc)) from exc
        return json.loads(raw) if raw else {}

    def list_items(self, path: str) -> list:
        data = self.request("GET", path)
        return data.get("data") or []


def ensure_widget(api: Api, spec: dict, existing: dict) -> str:
    found = existing.get(spec["name"])
    if found:
        print("[dashboard] виджет {!r} уже есть ({})".format(spec["name"], found))
        return found
    payload = {
        "name": spec["name"],
        "description": spec["description"],
        "view": spec["view"],
        "dimensions": [],
        "metrics": [{"measure": "value", "agg": "avg"}],
        "filters": [
            {
                "column": "name",
                "operator": "=",
                "value": spec["score_name"],
                "type": "string",
            }
        ],
        "chartType": "NUMBER",
    }
    created = api.request("POST", "/unstable/dashboard-widgets", payload)
    widget_id = created["id"]
    print("[dashboard] виджет {!r} создан ({})".format(spec["name"], widget_id))
    return widget_id


def ensure_dashboard(api: Api) -> tuple:
    dashboards = api.list_items("/unstable/dashboards?limit=100")
    for dash in dashboards:
        if dash.get("name") == DASHBOARD_NAME:
            print(
                "[dashboard] дашборд {!r} уже есть ({})".format(
                    DASHBOARD_NAME, dash["id"]
                )
            )
            return dash["id"], dash
    created = api.request(
        "POST",
        "/unstable/dashboards",
        {"name": DASHBOARD_NAME, "description": DASHBOARD_DESCRIPTION},
    )
    print("[dashboard] дашборд {!r} создан ({})".format(DASHBOARD_NAME, created["id"]))
    return created["id"], created


def main() -> int:
    host, public_key, secret_key = _config()
    api = Api(host, public_key, secret_key)
    print("Langfuse: {}".format(host))

    try:
        widgets = api.list_items("/unstable/dashboard-widgets?limit=100")
    except RuntimeError as exc:
        print("[dashboard] не удалось получить виджеты: {}".format(exc), file=sys.stderr)
        print(
            "[dashboard] Похоже, API дашбордов недоступно — нужен свежий self-hosted "
            "Langfuse v3 (образ langfuse/langfuse:3).",
            file=sys.stderr,
        )
        return 1

    existing_widgets = {widget["name"]: widget["id"] for widget in widgets}
    widget_ids = [ensure_widget(api, spec, existing_widgets) for spec in WIDGETS]

    dashboard_id, dashboard = ensure_dashboard(api)

    placed = set()
    for placement in (dashboard.get("definition") or {}).get("widgets") or []:
        if placement.get("type") == "widget" and placement.get("widgetId"):
            placed.add(placement["widgetId"])

    for index, (spec, widget_id) in enumerate(zip(WIDGETS, widget_ids)):
        if widget_id in placed:
            continue
        x = (index % 2) * GRID_WIDTH
        y = (index // 2) * GRID_HEIGHT
        api.request(
            "POST",
            "/unstable/dashboards/{}/placements".format(dashboard_id),
            {
                "type": "widget",
                "widgetId": widget_id,
                "x": x,
                "y": y,
                "width": GRID_WIDTH,
                "height": GRID_HEIGHT,
            },
        )
        print(
            "[dashboard] размещён виджет {!r} (x={}, y={})".format(spec["name"], x, y)
        )

    print(
        "\nГотово. Открой Langfuse UI -> Dashboards -> {!r}.".format(DASHBOARD_NAME)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
