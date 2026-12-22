# 🔭 langfuse-demo

Мини-проект, чтобы потыкать **Langfuse** с точки зрения observability моделей:
потрассировать вызовы LLM/агентов и посмотреть, что собирает платформа.

Стек ровно из [ресёрча](../../research/README.md):

- **Langfuse** — self-hosted, open-source платформа LLM-observability;
- **классический Python SDK** (`langfuse==2.60.10`) — совместим с self-hosted
  Langfuse v3 и с Langfuse Cloud;
- LLM-бэкенд **по умолчанию mock** (работает офлайн, без ключей и трат),
  опционально — реальный **Yandex AI Studio**.

## Что показывает каждый сценарий

Все сценарии создают трейсы, которые удобно смотреть в UI → «Traces».

| Сценарий           | Что демонстрирует                                                                 |
|--------------------|-----------------------------------------------------------------------------------|
| `generation`       | Одиночный вызов LLM: модель, usage (токены), latency, metadata, tags, session_id. |
| `chain`            | Пайплайн из шагов: trace → спаны (retrieve/build/verify) → generation. Вложенность, замер времени на шаг, WARNING на span. |
| `agent`            | Агент с инструментом: reasoning-генерация, спан инструмента-калькулятора, DEBUG-событие, итоговая генерация. |
| `scoring`          | Оценка качества: прикрепляем к трейсу score NUMERIC / CATEGORICAL / BOOLEAN и «LLM-as-judge». |
| `dashboards`       | Eval-трейсы и score'ы под дашборды метрик: schema validity, context precision/NDCG@k, faithfulness, tool selection, argument correctness. |
| `dataset`          | Создание датасета и добавление элементов — задел под эксперименты/evals. |
| `all`              | Все сценарии подряд (по умолчанию).                                              |

## Быстрый старт

### 1. Поднять self-hosted Langfuse

Требуется Docker (4+ core, ~16 GiB RAM — это требование полного стека Langfuse).
Стек: Postgres, ClickHouse, Redis, Langfuse web + worker, и **S3-эмулятор moto**
на хосте вместо MinIO (так работает даже там, где реестр Docker не отдаёт
образы MinIO — зеркала/прокси).

```bash
cp compose.env.example compose.env   # уже рабочий «из коробки», можно править
cp .env.example .env

# 1. установить зависимости (langfuse + python-dotenv + moto для S3-эмулятора)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. запустить S3-эмулятор (moto, порт 9100)
.venv/bin/python s3-emulator.py &
# или одной командой всё сразу:
task langfuse-up     # = s3-emulator.py & + docker compose up -d
```

UI будет доступен на http://localhost:3000 (логин админа из `compose.env`:
`admin@example.com` / `admin12345!`).

### 2. Запустить демо

```bash
task langfuse-demo                      # все сценарии (mock-LLM)
.venv/bin/python run.py all             # то же самое напрямую
.venv/bin/python run.py generation      # один сценарий
.venv/bin/python run.py agent --backend yandex  # реальный Yandex LLM
.venv/bin/python run.py scoring --session s-1   # свой session_id
.venv/bin/python run.py dashboards      # eval-трейсы для дашбордов метрик
.venv/bin/python setup-dashboards.py    # создать дашборд «LLM Quality Metrics»
```

После запуска скрипт печатает ссылки вида
`http://localhost:3000/trace/<id>` — открывай и смотри структуру трейса.

Остановка: `task langfuse-down` (compose down + остановка S3-эмулятора).

## Зачем мимо этого ходить в UI

- **Traces** — дерево `trace → span → generation/event` с таймингами каждого узла.
- **Generations** — отдельный вызов LLM: model, model parameters, input/output,
  usage (токены), latency. Видно, где и сколько токенов уходит.
- **Scores** — оценки качества (наш сценарий `scoring`): numeric, категориальная,
  boolean и judge-оценка отображаются на трейсе.
- **Datasets** — заготовка для экспериментов и сравнения версий модели/промпта.

## Дашборды метрик (`dashboards`)

Сценарий `dashboards` создаёт 18 eval-трейсов, каждый со score'ами, имена которых
совпадают с фильтрами виджетов дашборда. В наборе есть и «хорошие», и намеренно
«плохие» кейсы, поэтому на дашбордах видны не только 1.0, но и просадки метрик.

| Метрика (виджет)        | Score name (`name` в фильтре) | Тип     | Как считается                                                                  |
|-------------------------|-------------------------------|---------|--------------------------------------------------------------------------------|
| Schema validity rate    | `schema_validity`             | BOOLEAN | ответ One-Prompt парсится как JSON и соответствует схеме (avg boolean = rate)  |
| Context Precision@3     | `context_precision`           | NUMERIC | RAGAS Context Precision@3 по бинарной релевантности (rel > 0)                  |
| NDCG@3                  | `ndcg_at_k`                   | NUMERIC | NDCG@3 по graded-релевантности 0/1/2                                           |
| Faithfulness            | `faithfulness`                | NUMERIC | доля предложений ответа, подтверждённых контекстом (эвристика по стемам)      |
| Tool selection accuracy | `tool_selection_accuracy`     | BOOLEAN | выбранный инструмент входит в допустимое множество (avg boolean = rate)        |
| Argument correctness    | `argument_correctness`        | NUMERIC | доля корректных ожидаемых полей аргументов (не ставится при неверном tool)    |

Ожидаемые агрегаты на mock-бэкенде (их печатает `run.py dashboards`):

```
schema_validity=0.50  context_precision=0.62  ndcg_at_k=0.69
faithfulness=0.67  tool_selection_accuracy=0.83  argument_correctness=0.80
```

### Создать дашборд

Дашборд «LLM Quality Metrics» с 6 виджетами (`NUMBER`, фильтр `name = <score>`,
метрика `avg(value)`) создаётся скриптом через API Langfuse v3
(`/api/public/unstable/dashboards` + `/dashboard-widgets` + placements):

```bash
task langfuse-dashboards        # прогнать eval-трейсы (run.py dashboards)
task langfuse-dashboard-setup   # создать дашборд «LLM Quality Metrics»
# или напрямую:
.venv/bin/python run.py dashboards
.venv/bin/python setup-dashboards.py
```

Скрипт идемпотентный: повторный запуск переиспользует существующие виджеты и
дашборд. В UI дашборд появится в разделе **Dashboards**.

Ручная сборка в UI (если не хочется запускать скрипт): **Dashboards → New
dashboard → Add widget → view Scores (boolean/numeric) → фильтр Score name =
`<score name>` → Metric `avg(value)` → Chart type Big number**.

### Тестовые запросы

- **Schema validity (6 кейсов, One-Prompt → JSON):** классификация обращений в
  поддержку (`intent`, `priority`, `confidence`, `summary`); 3 валидных и 3 с
  ошибками (чужой enum + `confidence` строкой; текст вокруг JSON + выход за
  диапазон + пустой `summary`; plain text вместо JSON при prompt injection).
- **RAG (6 кейсов):** «Сколько идёт доставка заказа?», «Как вернуть деньги за
  бракованный товар?», «Можно ли вернуть товар, если он не подошёл?», «Почему не
  приходит SMS с кодом?», «Сколько идёт доставка и можно ли вернуть товар?»,
  «Какой телефон поддержки?». Для каждого зафиксированы ранжированная выдача
  top-3 с разметкой релевантности и ответ генератора (включая неподтверждённые
  контекстом утверждения).
- **Агент (6 кейсов):** «Посчитай 12*34», «Где мой заказ №48213?», «Отмени заказ
  55501, нашёл дешевле», «Верни деньги за заказ 77120, товар бракованный»,
  «Сколько стоит доставка в Москву?» (неверный инструмент), «Оформи возврат
  заказа 77120» (допустимы оба пути). Для каждого заданы допустимое множество
  инструментов и ожидаемые аргументы.

## Как устроен код

```
langfuse-demo/
├── docker-compose.yml        # self-hosted Langfuse v3 (без MinIO, S3 через moto)
├── compose.env(.example)     # переменные для композа (init-проект, ключи, S3-эндпоинт)
├── .env(.example)            # переменные для Python-демо
├── requirements.txt
├── s3-emulator.py            # локальный S3-эмулятор (moto) вместо MinIO
├── llm.py                    # LLM-клиент: mock + реальный Yandex AI Studio
├── demos.py                  # сценарии observability (trace/span/generation/score/dashboards/dataset)
├── setup-dashboards.py       # создание дашборда «LLM Quality Metrics» через API v3
└── run.py                    # CLI: выбор сценария и бэкенда
```

## Заметки

- **Почему SDK `2.60.10`?** Это классический low-level SDK, который работает с
  self-hosted Langfuse **v3** (и его поднимает `docker-compose.yml`). Раздел
  «свежайший» SDK v5 требует уже Langfuse v4/Cloud и другой API — для первого
  знакомства с observable-концепциями классический вариант проще и понятнее.
- **Mock vs Yandex.** Без бэкенда `yandex` демо работает офлайн: usage и
  задержки имитируются. Для реальных данных задай `YC_API_KEY`, `YC_FOLDER_ID`
  (см. `.env`) и запусти с `--backend yandex`.
- **Секреты.** Ключи в `compose.env.example`/`.env.example` — демо-ключи для
  локального запуска. В проде всегда генерируй свои.
- **Почему moto, а не MinIO?** Langfuse v3 требует рабочий S3-эндпоинт даже для
  базового ingestion, а образы `minio/minio` не отдаются в ряде окружений
  (зеркала Docker Hub с TLS-timeout/404). Поэтому MinIO заменён на чистый
  Python S3-эмулятор `moto` (`s3-emulator.py`, порт 9100), а контейнеры ходят
  к нему через `host.docker.internal`. Если у тебя обычный Docker Hub — при
  желании можно вернуть MinIO, заменив в compose S3-эндпоинты.
- Остановить стек: `task langfuse-down` или
  `docker compose --env-file compose.env down` (при желании `-v` — удалить
  данные). S3-эмулятор при этом тоже остановится.
- **Конфликт host-портов.** Postgres (5432), Redis (6379) и ClickHouse (9000)
  пробрасываются на хост только для отладки; если эти порты уже заняты другим
  локальным стеком, подними Langfuse с override, который оставляет только UI
  (3000) и worker (3030):

  ```bash
  docker compose --env-file compose.env \
    -f docker-compose.yml -f docker-compose.no-host-ports.yml up -d
  ```

  Остановка тем же набором файлов: `docker compose --env-file compose.env
  -f docker-compose.yml -f docker-compose.no-host-ports.yml down`.