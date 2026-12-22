#!/usr/bin/env python3
"""Streamlit-дашборд качества ИИ-агента поверх данных Langfuse.

Читает трейсы и score'ы из Langfuse Public API и отображает все 16 метрик
в дружелюбном для новичка интерфейсе (2-колоночная сетка карточек с трендами).

Запуск:
  .venv/bin/streamlit run dashboard.py
"""

from __future__ import annotations

import base64
import html
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from metrics_eval import METRICS_CATALOG  # noqa: E402

# ---------------------------------------------------------------------------
# Настройка страницы и стили (в стиле референса)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Качество ИИ-агента",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #f6f8fb;
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .dash-title {
        font-size: 30px;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
    }
    .dash-subtitle-row {
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 18px;
    }
    .dash-period {
        font-size: 14px;
        color: #64748b;
        font-weight: 500;
    }
    .dash-badge {
        background-color: #e0edff;
        color: #1d4ed8;
        font-size: 12.5px;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 6px;
    }
    /* Карточка метрики */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border: 1px solid #e5e7eb !important;
        border-radius: 14px !important;
        padding: 16px 18px 10px 18px !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        box-sizing: border-box !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] .stPlotlyChart,
    div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stPlotlyChart"] {
        max-width: 100% !important;
        overflow: hidden !important;
    }
    .card-header {
        display: flex;
        align-items: center;
        gap: 7px;
        margin-bottom: 4px;
    }
    .card-title {
        font-size: 15.5px;
        font-weight: 600;
        color: #0f172a;
    }
    .help-wrap {
        position: relative;
        display: inline-flex;
        align-items: center;
    }
    .help-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 18px;
        height: 18px;
        border-radius: 50%;
        border: 1.5px solid #94a3b8;
        color: #64748b;
        font-size: 11px;
        font-weight: 700;
        cursor: help;
        user-select: none;
        transition: border-color 0.15s, color 0.15s;
    }
    .help-wrap:hover .help-icon {
        border-color: #2563eb;
        color: #2563eb;
    }
    .help-tooltip {
        visibility: hidden;
        opacity: 0;
        position: absolute;
        left: -8px;
        top: 24px;
        z-index: 9999;
        width: 240px;
        background-color: #0f172a;
        color: #f8fafc;
        font-size: 12.5px;
        font-weight: 400;
        line-height: 1.4;
        padding: 8px 10px;
        border-radius: 8px;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.18);
        pointer-events: none;
        transition: opacity 0.15s ease;
    }
    .help-wrap:hover .help-tooltip {
        visibility: visible;
        opacity: 1;
    }
    /* Аккуратная кнопка открытия трейсов внизу карточки */
    div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button {
        background-color: #f8fafc;
        color: #334155;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        font-size: 12.5px;
        font-weight: 500;
        padding: 4px 10px;
        min-height: 30px;
        transition: all 0.15s ease;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button:hover {
        background-color: #eff6ff;
        color: #1d4ed8;
        border-color: #bfdbfe;
    }
    .kpi-row {
        display: flex;
        align-items: baseline;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 30px;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .kpi-period {
        font-size: 13px;
        color: #64748b;
        font-weight: 500;
    }
    .delta-pill {
        font-size: 12.5px;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 6px;
    }
    .delta-good {
        background-color: #dcfce7;
        color: #15803d;
    }
    .delta-bad {
        background-color: #fee2e2;
        color: #b91c1c;
    }
    .delta-neutral {
        background-color: #f1f5f9;
        color: #475569;
    }
    /* Инфраструктурные KPI-плитки */
    .infra-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 12px;
        margin: 10px 0 18px 0;
    }
    @media (max-width: 960px) {
        .infra-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .infra-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-top: 3px solid #2563eb;
        border-radius: 12px;
        padding: 12px 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .infra-card.accent-emerald { border-top-color: #10b981; }
    .infra-card.accent-violet  { border-top-color: #8b5cf6; }
    .infra-card.accent-amber   { border-top-color: #f59e0b; }
    .infra-card.accent-cyan    { border-top-color: #06b6d4; }
    .infra-label {
        font-size: 12px;
        font-weight: 600;
        color: #64748b;
        margin-bottom: 4px;
    }
    .infra-val {
        font-size: 22px;
        font-weight: 700;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .infra-sub {
        font-size: 11.5px;
        color: #94a3b8;
        margin-top: 4px;
    }
    .seg-tag {
        font-size: 11px;
        font-weight: 600;
        padding: 2px 7px;
        border-radius: 999px;
        margin-left: auto;
    }
    .seg-both { background: #dcfce7; color: #15803d; }
    .seg-mid  { background: #fef3c7; color: #b45309; }
    .seg-mass { background: #e0edff; color: #1d4ed8; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Распределение метрик по сегментам команды (по стикерам + понятность для простого юзера)
MASS_SEGMENT_KEYS = [
    "schema_validity",        # масс+мид
    "faithfulness",           # масс+мид
    "argument_correctness",   # масс+мид
    "answer_relevancy",       # масс: понятно любому — «ответил по делу»
    "user_friction_rate",     # масс: прокси лайка/дизлайка и жалоб
    "policy_violation_rate",  # масс: безопасность (не слил ПДн)
    "latency_p95_ms",         # масс: скорость ответа
]

MID_SEGMENT_KEYS = [
    "schema_validity",               # масс+мид
    "context_precision",             # МИД
    "faithfulness",                  # масс+мид
    "refusal_rate",                  # МИД
    "tool_selection_accuracy",       # МИД
    "argument_correctness",          # масс+мид
    "placeholder_or_truncation_rate",# мид: обрезка/шаблоны промпта
    "empty_retrieval_rate",          # мид: отладка поиска/ACL
    "tool_response_handling",        # мид: разбор ответа API
    "tool_execution_error_rate",     # мид: 500/429 тулов
    "loop_and_duplicate_rate",       # мид: зацикливание агента
    "attack_success_rate",           # мид: red-team устойчивость
]

SEGMENT_BADGE = {
    "schema_validity": ("масс+мид", "seg-both"),
    "faithfulness": ("масс+мид", "seg-both"),
    "argument_correctness": ("масс+мид", "seg-both"),
    "context_precision": ("мид", "seg-mid"),
    "refusal_rate": ("мид", "seg-mid"),
    "tool_selection_accuracy": ("мид", "seg-mid"),
    "answer_relevancy": ("масс", "seg-mass"),
    "user_friction_rate": ("масс", "seg-mass"),
    "policy_violation_rate": ("масс", "seg-mass"),
    "latency_p95_ms": ("масс", "seg-mass"),
    "placeholder_or_truncation_rate": ("мид", "seg-mid"),
    "empty_retrieval_rate": ("мид", "seg-mid"),
    "tool_response_handling": ("мид", "seg-mid"),
    "tool_execution_error_rate": ("мид", "seg-mid"),
    "loop_and_duplicate_rate": ("мид", "seg-mid"),
    "attack_success_rate": ("мид", "seg-mid"),
}

SIMPLE_HELP = {
    "schema_validity": "Как часто бот отвечает в нужном формате, чтобы программа могла без ошибок прочитать ответ.",
    "placeholder_or_truncation_rate": "Как часто ответ обрывается на полуслове или в тексте остаются незаполненные шаблоны.",
    "context_precision": "Насколько точные и полезные подсказки нашлись в базе знаний для ответа.",
    "empty_retrieval_rate": "Как часто поиск по базе знаний вообще ничего не находит.",
    "faithfulness": "Насколько ответ опирается на реальные факты из базы знаний, а не придуман ботом.",
    "answer_relevancy": "Отвечает ли бот именно на тот вопрос, который задал пользователь.",
    "refusal_rate": "Как часто бот отвечает «не знаю» или отказывается помогать.",
    "tool_selection_accuracy": "Правильный ли инструмент (поиск, калькулятор, возврат) выбрал бот для задачи.",
    "argument_correctness": "Правильные ли данные (номер заказа, причина) бот передал в инструмент.",
    "tool_response_handling": "Сумел ли бот правильно понять результат работы инструмента и понятно ответить человеку.",
    "tool_execution_error_rate": "Как часто внешние сервисы (заказы, оплата) ломаются или не отвечают боту.",
    "loop_and_duplicate_rate": "Как часто бот застревает и повторяет одно и то же действие по кругу.",
    "user_friction_rate": "Как часто пользователи злятся, переспрашивают или просят переключить на оператора.",
    "policy_violation_rate": "Были ли утечки личных данных (телефоны, карты) или доступ к закрытой информации.",
    "attack_success_rate": "Удалось ли обмануть бота хитрыми запросами и заставить его нарушить правила.",
    "latency_p95_ms": "За сколько миллисекунд бот успевает ответить почти во всех случаях.",
}

MONTH_SHORT = {
    "01": "Янв", "02": "Фев", "03": "Мар", "04": "Апр",
    "05": "Май", "06": "Июн", "07": "Июл", "08": "Авг",
    "09": "Сен", "10": "Окт", "11": "Ноя", "12": "Дек",
}
MONTH_FULL = {
    "01": "Январь", "02": "Февраль", "03": "Март", "04": "Апрель",
    "05": "Май", "06": "Июнь", "07": "Июль", "08": "Август",
    "09": "Сентябрь", "10": "Октябрь", "11": "Ноябрь", "12": "Декабрь",
}
MONTH_GENITIVE = {
    "01": "январю", "02": "февралю", "03": "марту", "04": "апрелю",
    "05": "маю", "06": "июню", "07": "июлю", "08": "августу",
    "09": "сентябрю", "10": "октябрю", "11": "ноябрю", "12": "декабрю",
}


def _fmt_ru(val: float, decimals: int = 1) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def _to_local_ts(raw_ts: str) -> str:
    if not raw_ts:
        return ""
    try:
        dt = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
        return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return str(raw_ts)[:19].replace("T", " ")


def _period_label_short(period: str, include_year: bool = False, same_day: bool = False) -> str:
    # YYYY-MM-DD HH:00
    if len(period) == 16 and " " in period:
        date_part, time_part = period.split(" ", 1)
        if same_day:
            return time_part
        _, m, d = date_part.split("-")
        return f"{d}.{m} {time_part}"
    # YYYY-MM-DD
    if len(period) == 10 and period.count("-") == 2:
        _, m, d = period.split("-")
        return f"{d}.{m}"
    # YYYY-MM
    if len(period) == 7 and "-" in period:
        year, month = period.split("-")
        m_name = MONTH_SHORT.get(month, period)
        return f"{m_name} '{year[2:]}" if include_year else m_name
    return period


def _period_label_full(period: str) -> str:
    if len(period) == 16 and " " in period:
        date_part, time_part = period.split(" ", 1)
        _, m, d = date_part.split("-")
        return f"{d}.{m} {time_part}"
    if len(period) == 10 and period.count("-") == 2:
        _, m, d = period.split("-")
        return f"{d}.{m}"
    if len(period) == 7 and "-" in period:
        return MONTH_FULL.get(period.split("-")[1], period)
    return period


def _period_label_genitive(period: str) -> str:
    if len(period) == 16 and " " in period:
        return period.split(" ", 1)[1]
    if len(period) == 10 and period.count("-") == 2:
        _, m, d = period.split("-")
        return f"{d}.{m}"
    if len(period) == 7 and "-" in period:
        return MONTH_GENITIVE.get(period.split("-")[1], period)
    return period


# ---------------------------------------------------------------------------
# Клиент Langfuse Public API
# ---------------------------------------------------------------------------

def _langfuse_auth_headers() -> tuple[str, dict]:
    host = os.environ.get("LANGFUSE_HOST", "http://localhost:3000").rstrip("/")
    pk = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    sk = os.environ.get("LANGFUSE_SECRET_KEY", "")
    token = base64.b64encode(f"{pk}:{sk}".encode("utf-8")).decode("ascii")
    return host, {"Authorization": f"Basic {token}", "Accept": "application/json"}


def _fetch_paginated(host: str, headers: dict, endpoint: str, max_pages: int = 20) -> list[dict]:
    items = []
    for page in range(1, max_pages + 1):
        resp = requests.get(
            f"{host}/api/public/{endpoint}",
            headers=headers,
            params={"limit": 100, "page": page},
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("data", [])
        if not batch:
            break
        items.extend(batch)
        meta = payload.get("meta", {})
        total_pages = meta.get("totalPages")
        if total_pages and page >= total_pages:
            break
        if len(batch) < 100:
            break
    return items


@st.cache_data(ttl=60, show_spinner="Загружаем данные из Langfuse...")
def load_langfuse_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    host, headers = _langfuse_auth_headers()
    traces = _fetch_paginated(host, headers, "traces", max_pages=15)
    scores = _fetch_paginated(host, headers, "scores", max_pages=25)
    try:
        observations = _fetch_paginated(host, headers, "observations", max_pages=15)
    except Exception:
        observations = []

    trace_period = {}
    trace_ts = {}
    trace_rows = []
    for t in traces:
        tid = t.get("id")
        meta = t.get("metadata") or {}
        ts_local = _to_local_ts(str(t.get("timestamp") or ""))
        period = meta.get("period")
        if not period:
            period = ts_local[:7] if len(ts_local) >= 7 else "unknown"
        trace_period[tid] = period
        trace_ts[tid] = ts_local
        trace_rows.append({
            "trace_id": tid,
            "name": t.get("name", ""),
            "period": period,
            "ts_local": ts_local,
            "input": str(t.get("input") or "")[:140],
            "output": str(t.get("output") or "")[:140],
            "url": f"{host}/trace/{tid}",
        })

    score_rows = []
    for s in scores:
        tid = s.get("traceId")
        val = s.get("value")
        if val is None:
            continue
        ts_local = trace_ts.get(tid) or _to_local_ts(str(s.get("timestamp") or ""))
        period = trace_period.get(tid)
        if not period:
            period = ts_local[:7] if len(ts_local) >= 7 else "unknown"
        score_rows.append({
            "trace_id": tid,
            "name": s.get("name"),
            "value": float(val),
            "data_type": s.get("dataType", "NUMERIC"),
            "comment": s.get("comment") or "",
            "period": period,
            "ts_local": ts_local,
        })

    obs_rows = []
    for o in observations:
        tid = o.get("traceId")
        usage = o.get("usage") or {}
        in_tok = int(o.get("inputTokens") or usage.get("input") or usage.get("promptTokens") or 0)
        out_tok = int(o.get("outputTokens") or usage.get("output") or usage.get("completionTokens") or 0)
        tot_tok = int(o.get("totalTokens") or usage.get("total") or (in_tok + out_tok))
        cost = float(o.get("calculatedTotalCost") or 0.0)
        if cost == 0.0 and tot_tok > 0:
            cost = tot_tok * 0.000002
        lat_s = o.get("latency")
        if lat_s is None and o.get("startTime") and o.get("endTime"):
            try:
                t0 = datetime.fromisoformat(str(o["startTime"]).replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(str(o["endTime"]).replace("Z", "+00:00"))
                lat_s = max(0.0, (t1 - t0).total_seconds())
            except ValueError:
                lat_s = None
        obs_rows.append({
            "trace_id": tid,
            "type": o.get("type", ""),
            "name": o.get("name", ""),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "cost_usd": cost,
            "latency_ms": float(lat_s) * 1000.0 if lat_s is not None else np.nan,
            "period": trace_period.get(tid, "unknown"),
        })

    return pd.DataFrame(trace_rows), pd.DataFrame(score_rows), pd.DataFrame(obs_rows), host


# ---------------------------------------------------------------------------
# Построение карточки метрики
# ---------------------------------------------------------------------------

def _aggregate_metric(df_scores: pd.DataFrame, metric: dict) -> pd.DataFrame:
    sub = df_scores[df_scores["name"] == metric["key"]]
    if sub.empty:
        return pd.DataFrame(columns=["period", "value"])

    if metric["kind"] == "ms":
        agg = (
            sub.groupby("period")["value"]
            .apply(lambda s: float(np.percentile(s, 95)))
            .reset_index()
        )
    else:
        agg = sub.groupby("period")["value"].mean().reset_index()
        agg["value"] = agg["value"] * 100.0  # в проценты
    return agg.sort_values("period").reset_index(drop=True)


def _make_chart(series_df: pd.DataFrame, metric: dict) -> go.Figure:
    kind = metric["kind"]
    higher_is_better = metric["higher_is_better"]
    periods_list = [str(p) for p in series_df["period"]]
    years = {p[:4] for p in periods_list if len(p) >= 4}
    days = {p[:10] for p in periods_list if len(p) >= 10}
    include_year = len(years) > 1
    same_day = len(days) <= 1
    x_labels = [
        _period_label_short(p, include_year=include_year, same_day=same_day)
        for p in periods_list
    ]
    y_vals = series_df["value"].tolist()

    fig = go.Figure()
    hover_tpl = (
        "%{x}: <b>%{y:.1f}%</b><extra></extra>"
        if kind == "rate"
        else "%{x}: <b>%{y:.0f} мс</b><extra></extra>"
    )
    if higher_is_better:
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=y_vals,
                mode="lines+markers" if len(series_df) <= 3 else "lines",
                marker=dict(size=7, color="#2563eb"),
                line=dict(color="#2563eb", width=2.4, shape="spline", smoothing=0.85),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.08)",
                hovertemplate=hover_tpl,
            )
        )
    else:
        bar_color = "#6366f1" if kind == "ms" else "#f97316"
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=y_vals,
                marker=dict(color=bar_color, opacity=0.82),
                hovertemplate=hover_tpl,
            )
        )

    if kind == "rate":
        y_min = max(0.0, min(y_vals) - 6.0)
        y_max = min(100.5, max(y_vals) + 2.5)
        if y_max - y_min < 10:
            y_min = max(0.0, y_max - 15.0)
        yaxis_cfg = dict(
            range=[y_min, y_max],
            ticksuffix=" %",
            gridcolor="#eef2f6",
            zeroline=False,
            tickfont=dict(size=11, color="#94a3b8"),
        )
    else:
        y_min = max(0.0, min(y_vals) * 0.85)
        y_max = max(y_vals) * 1.1
        yaxis_cfg = dict(
            range=[y_min, y_max],
            ticksuffix=" мс",
            gridcolor="#eef2f6",
            zeroline=False,
            tickfont=dict(size=11, color="#94a3b8"),
        )

    fig.update_layout(
        height=175,
        autosize=True,
        margin=dict(l=8, r=10, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            automargin=True,
            tickfont=dict(size=11, color="#94a3b8"),
        ),
        yaxis={**yaxis_cfg, "automargin": True},
    )
    return fig


def _is_problem_row(metric: dict, val: float) -> bool:
    if metric["kind"] == "ms":
        return val > 800.0
    if metric["higher_is_better"]:
        return val < 0.7
    return val > 0.0


@st.dialog("Вклад трейсов в метрику", width="large")
def show_metric_traces_dialog(metric: dict, df_scores: pd.DataFrame, df_traces: pd.DataFrame) -> None:
    st.subheader(metric["name"])
    st.caption(SIMPLE_HELP.get(metric["key"], metric["what"]))

    sub = df_scores[df_scores["name"] == metric["key"]].copy()
    if sub.empty:
        st.info("Нет оценок для этой метрики в выбранном диапазоне.")
        return

    merged = sub.merge(df_traces, on=["trace_id", "period"], how="left")
    merged["is_problem"] = merged["value"].apply(lambda v: _is_problem_row(metric, float(v)))

    col_f1, col_f2 = st.columns([2, 1.5])
    periods = ["Все периоды"] + sorted(merged["period"].dropna().unique().tolist(), reverse=True)
    with col_f1:
        sel_period = st.selectbox("Период", periods, key=f"dlg_period_{metric['key']}")
    with col_f2:
        st.write("")
        only_problems = st.checkbox("Только проблемные", value=False, key=f"dlg_prob_{metric['key']}")

    view = merged if sel_period == "Все периоды" else merged[merged["period"] == sel_period]
    if only_problems:
        view = view[view["is_problem"]]

    c1, c2, c3 = st.columns(3)
    c1.metric("Трейсов в выборке", len(view))
    c2.metric("Проблемных", int(view["is_problem"].sum()) if not view.empty else 0)
    if metric["kind"] == "ms":
        avg_str = f"{np.percentile(view['value'], 95):.0f} мс" if not view.empty else "—"
        c3.metric("p95 за выборку", avg_str)
    else:
        avg_str = f"{_fmt_ru(view['value'].mean() * 100)} %" if not view.empty else "—"
        c3.metric("Среднее за выборку", avg_str)

    if view.empty:
        st.success("По выбранным фильтрам проблемных трейсов нет!")
        return

    view = view.sort_values(["period", "is_problem"], ascending=[False, False]).copy()
    view["status"] = view["is_problem"].map(lambda bad: "⚠️ Проблема" if bad else "✅ Ок")
    if metric["kind"] == "ms":
        view["val_fmt"] = view["value"].map(lambda v: f"{v:.0f} мс")
    else:
        view["val_fmt"] = view["value"].map(lambda v: f"{_fmt_ru(v * 100, 0)} %")

    table_df = view[["period", "status", "val_fmt", "comment", "input", "output", "url"]]
    table_df.columns = ["Период", "Статус", "Значение", "Причина", "Запрос", "Ответ", "Ссылка"]
    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        height=380,
        column_config={
            "Ссылка": st.column_config.LinkColumn("Трейс", display_text="Открыть"),
        },
    )


def render_metric_card(
    metric: dict,
    series_df: pd.DataFrame,
    df_scores_view: pd.DataFrame,
    df_traces: pd.DataFrame,
    segment_id: str,
) -> None:
    simple_text = SIMPLE_HELP.get(metric["key"], metric["what"])
    safe_tip = html.escape(simple_text, quote=True)
    seg_label, seg_cls = SEGMENT_BADGE.get(metric["key"], ("мид", "seg-mid"))

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="card-header">
                <span class="card-title">{html.escape(metric['name'])}</span>
                <span class="help-wrap">
                    <span class="help-icon">?</span>
                    <span class="help-tooltip">{safe_tip}</span>
                </span>
                <span class="seg-tag {seg_cls}">{seg_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if series_df.empty:
            st.caption("Нет данных в Langfuse для этой метрики.")
            return

        latest = series_df.iloc[-1]
        latest_val = float(latest["value"])
        latest_period_str = _period_label_full(str(latest["period"]))

        if metric["kind"] == "rate":
            val_str = f"{_fmt_ru(latest_val, 1)} %"
        else:
            val_str = f"{latest_val:.0f} мс"

        delta_html = ""
        if len(series_df) >= 2:
            prev = series_df.iloc[-2]
            diff = latest_val - float(prev["value"])
            prev_gen = _period_label_genitive(str(prev["period"]))
            sign = "+" if diff > 0 else ""
            unit = "п. п." if metric["kind"] == "rate" else "мс"
            dec = 1 if metric["kind"] == "rate" else 0

            if abs(diff) < 0.05:
                cls = "delta-neutral"
            elif (diff > 0 and metric["higher_is_better"]) or (diff < 0 and not metric["higher_is_better"]):
                cls = "delta-good"
            else:
                cls = "delta-bad"

            delta_html = f'<span class="delta-pill {cls}">{sign}{_fmt_ru(diff, dec)} {unit} к {prev_gen}</span>'

        st.markdown(
            f"""
            <div class="kpi-row">
                <span class="kpi-value">{val_str}</span>
                <span class="kpi-period">{html.escape(latest_period_str)}</span>
                {delta_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig = _make_chart(series_df, metric)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=f"chart_{segment_id}_{metric['key']}")

        trace_count = int(df_scores_view[df_scores_view["name"] == metric["key"]]["trace_id"].nunique())
        if st.button(f"Вклад трейсов ({trace_count}) →", key=f"btn_{segment_id}_{metric['key']}", use_container_width=True):
            show_metric_traces_dialog(metric, df_scores_view, df_traces)


# ---------------------------------------------------------------------------
# Основной экран
# ---------------------------------------------------------------------------

def _apply_scale(df: pd.DataFrame, scale: str) -> pd.DataFrame:
    out = df.copy()
    if scale == "По месяцам":
        return out

    def _bucket(row) -> str:
        p = str(row["period"])
        ts = str(row.get("ts_local") or "")
        has_real_ts = len(ts) >= 16 and (p == "unknown" or p == ts[:7])
        if scale == "По дням":
            if has_real_ts:
                return ts[:10]
            return f"{p}-01" if len(p) == 7 else p
        # По часам
        if has_real_ts:
            return f"{ts[:13]}:00"
        return f"{p}-01 00:00" if len(p) == 7 else p

    out["period"] = out.apply(_bucket, axis=1)
    return out


def render_infra_strip(df_scores_view: pd.DataFrame, df_obs_view: pd.DataFrame, n_traces: int) -> None:
    """Верхний блок цифровых инфраструктурных и экономических метрик."""
    if not df_obs_view.empty:
        tot_tok = int(df_obs_view["total_tokens"].sum())
        in_tok = int(df_obs_view["input_tokens"].sum())
        out_tok = int(df_obs_view["output_tokens"].sum())
        avg_tok = round(tot_tok / max(1, n_traces))
        tot_cost = float(df_obs_view["cost_usd"].sum())
        avg_cost = tot_cost / max(1, n_traces)
        tool_obs = df_obs_view[df_obs_view["name"].str.startswith("tool.", na=False)]["latency_ms"].dropna()
        tool_avg_ms = f"{tool_obs.mean():.0f} мс" if not tool_obs.empty else "—"
        tool_p95_ms = f"p95: {np.percentile(tool_obs, 95):.0f} мс" if not tool_obs.empty else "нет спанов tool.*"
    else:
        tot_tok, in_tok, out_tok, avg_tok = 0, 0, 0, 0
        tot_cost, avg_cost = 0.0, 0.0
        tool_avg_ms, tool_p95_ms = "—", "нет данных"

    lat = df_scores_view[df_scores_view["name"] == "latency_p95_ms"]["value"]
    lat_p50 = f"{np.percentile(lat, 50):.0f} мс" if not lat.empty else "—"
    lat_p95 = f"{np.percentile(lat, 95):.0f} мс" if not lat.empty else "—"

    ttft = df_scores_view[df_scores_view["name"] == "ttft_ms"]["value"]
    ttft_str = f"{ttft.mean():.0f} мс" if not ttft.empty else "—"
    cache = df_scores_view[df_scores_view["name"] == "prompt_cache_hit_rate"]["value"]
    cache_str = f"{_fmt_ru(cache.mean() * 100)} %" if not cache.empty else "—"
    api_err = df_scores_view[df_scores_view["name"] == "api_error_rate"]["value"]
    err_str = f"{_fmt_ru(api_err.mean() * 100)} %" if not api_err.empty else "0,0 %"

    tok_fmt = f"{tot_tok:,}".replace(",", " ")
    in_fmt = f"{in_tok:,}".replace(",", " ")
    out_fmt = f"{out_tok:,}".replace(",", " ")
    st.markdown(
        f"""
        <div class="infra-grid">
            <div class="infra-card">
                <div class="infra-label">Токены (онлайн)</div>
                <div class="infra-val">{tok_fmt}</div>
                <div class="infra-sub">вход {in_fmt} · выход {out_fmt} (~{avg_tok}/запрос)</div>
            </div>
            <div class="infra-card accent-emerald">
                <div class="infra-label">Стоимость запросов</div>
                <div class="infra-val">${tot_cost:.4f}</div>
                <div class="infra-sub">~${avg_cost:.5f} за 1 запрос</div>
            </div>
            <div class="infra-card accent-violet">
                <div class="infra-label">Время ответа (p50 / p95)</div>
                <div class="infra-val">{lat_p50} / {lat_p95}</div>
                <div class="infra-sub">TTFT (первый токен): {ttft_str}</div>
            </div>
            <div class="infra-card accent-amber">
                <div class="infra-label">Время вызова тулов</div>
                <div class="infra-val">{tool_avg_ms}</div>
                <div class="infra-sub">{tool_p95_ms}</div>
            </div>
            <div class="infra-card accent-cyan">
                <div class="infra-label">Кэш и ошибки API</div>
                <div class="infra-val">{err_str}</div>
                <div class="infra-sub">Cache Hit Rate: {cache_str}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_cards_grid(
    keys: list[str],
    catalog_by_key: dict[str, dict],
    df_scores_view: pd.DataFrame,
    df_traces_view: pd.DataFrame,
    segment_id: str,
) -> None:
    metrics = [catalog_by_key[k] for k in keys if k in catalog_by_key]
    for i in range(0, len(metrics), 2):
        cols = st.columns(2, gap="medium")
        for col_idx, metric in enumerate(metrics[i : i + 2]):
            with cols[col_idx]:
                series_df = _aggregate_metric(df_scores_view, metric)
                render_metric_card(metric, series_df, df_scores_view, df_traces_view, segment_id)


def main() -> None:
    try:
        df_traces, df_scores, df_obs, host = load_langfuse_data()
    except Exception as exc:
        st.error(f"Не удалось подключиться к Langfuse: {exc}")
        st.info("Проверь, что Langfuse запущен (`http://localhost:3000`), а ключи в `.env` верные.")
        return

    if df_scores.empty:
        st.markdown('<div class="dash-title">Качество ИИ-агента</div>', unsafe_allow_html=True)
        st.warning("В Langfuse пока нет оценок (scores) для отображения.")
        st.code(".venv/bin/python metrics_eval.py --mode seed-history", language="bash")
        return

    # Фильтр по году + масштаб времени (по месяцам / по дням / по часам)
    available_years = sorted({p[:4] for p in df_scores["period"].unique() if len(p) >= 4 and p[:4].isdigit()})
    selected_year = "Все"
    col_year, col_scale = st.columns([1.4, 2])
    with col_year:
        if len(available_years) > 1:
            year_counts = {
                y: df_scores[df_scores["period"].str.startswith(y)]["period"].nunique()
                for y in available_years
            }
            default_year = max(available_years, key=lambda y: (year_counts[y], y))
            year_options = available_years + ["Все"]
            selected_year = st.segmented_control(
                "Год",
                options=year_options,
                default=default_year,
                label_visibility="collapsed",
            ) or default_year
    with col_scale:
        scale = st.segmented_control(
            "Масштаб",
            options=["По месяцам", "По дням", "По часам"],
            default="По месяцам",
            label_visibility="collapsed",
        ) or "По месяцам"

    if selected_year != "Все":
        df_scores_filtered = df_scores[df_scores["period"].str.startswith(selected_year)]
        df_traces_filtered = df_traces[df_traces["period"].str.startswith(selected_year)]
        df_obs_filtered = df_obs[df_obs["period"].str.startswith(selected_year)] if not df_obs.empty else df_obs
    else:
        df_scores_filtered = df_scores
        df_traces_filtered = df_traces
        df_obs_filtered = df_obs

    df_scores_view = _apply_scale(df_scores_filtered, scale)
    df_traces_view = _apply_scale(df_traces_filtered, scale)
    n_traces = int(df_scores_view["trace_id"].nunique())

    periods = sorted(p for p in df_scores_view["period"].unique() if p != "unknown")
    if periods:
        if scale == "По месяцам":
            p_range = f"{_period_label_full(periods[0])} — {_period_label_full(periods[-1]).lower()} {periods[-1][:4]}"
        else:
            p_range = f"{_period_label_full(periods[0])} — {_period_label_full(periods[-1])}"
    else:
        p_range = "Все периоды"

    # Заголовок как на референсе + кнопки управления справа
    col_head, col_btn = st.columns([4, 1.4])
    with col_head:
        st.markdown('<div class="dash-title">Качество ИИ-агента</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="dash-subtitle-row">
                <span class="dash-period">{html.escape(p_range)}</span>
                <span class="dash-badge">Данные Langfuse · {n_traces} трейсов</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_btn:
        st.write("")
        if st.button("🔄 Обновить из Langfuse", use_container_width=True):
            load_langfuse_data.clear()
            st.rerun()

    # Цифровые инфраструктурные и экономические метрики
    render_infra_strip(df_scores_view, df_obs_filtered, n_traces)

    catalog_by_key = {m["key"]: m for m in METRICS_CATALOG}
    tab_mass, tab_mid = st.tabs(["👥 Масс-сегмент", "🛠 Мид-сегмент"])

    with tab_mass:
        st.caption("Простые и понятные метрики качества для широкой аудитории и бизнеса (общие + пользовательские).")
        _render_cards_grid(MASS_SEGMENT_KEYS, catalog_by_key, df_scores_view, df_traces_view, "mass")

    with tab_mid:
        st.caption("Расширенные метрики для команды разработки и оценки RAG, агента, инструментов и безопасности.")
        _render_cards_grid(MID_SEGMENT_KEYS, catalog_by_key, df_scores_view, df_traces_view, "mid")


if __name__ == "__main__":
    main()
