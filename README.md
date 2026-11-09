# Цифровой деканат

Чат-бот первой линии поддержки студентов: заказ справок, расписание, ответы по регламентам вуза
(RAG на локальной LLM) и передача сложных обращений сотруднику.

Требования — [техническое задание](docs/ТЗ_Цифровой_деканат.pdf) (ГОСТ 19.201-78).

## Стек

Python 3.12 · FastAPI · PostgreSQL 16 + pgvector · Redis 7 · sentence-transformers (BGE-M3, bge-reranker-v2-m3, CPU) · aiogram 3 ·
LLM через OpenAI-совместимый API (dev — Ollama, prod — vLLM) · Docker Compose.

## Быстрый старт (Windows, dev)

Нужны: [uv](https://docs.astral.sh/uv/), Docker Desktop, [Ollama](https://ollama.com/download).

```bash
cp .env.example .env
uv sync
docker compose up -d db redis
uv run alembic upgrade head
ollama pull qwen3:4b-instruct-2507-q4_K_M
uv run uvicorn app.main:app --reload
```

Проверка: http://localhost:8000/health/ready и документация API http://localhost:8000/docs.

Сотрудник для панели оператора и админки (пароль спросит в терминале):

```bash
uv run python -m app.cli create-staff admin --name "Администратор" --role admin
```

Вход — `POST /staff/login`, дальше токен в заголовке `Authorization: Bearer …`.

База знаний: документы загружаются через `POST /admin/kb/documents` или из терминала
и индексируются автоматически. При первой индексации/вопросе скачиваются модели
эмбеддингов и реранкера (~4,5 ГБ, ОЗУ ~5 ГБ). Без моделей — `RAG_ENABLED=false`.

```bash
uv run python -m app.cli kb-import eval/sample/polozhenie_kontrol.html --title "Положение о текущем контроле успеваемости и промежуточной аттестации обучающихся" --edition 2025
uv run python -m eval.run --dataset eval/sample/dataset.jsonl   # оценка RAG, см. eval/README.md
```

Всё в контейнерах (Ollama — нативно на хосте или профилем `llm`):

```bash
docker compose up -d --build
docker compose --profile llm up -d   # Ollama в контейнере с GPU
```

## Разработка

```bash
uv run pytest                                   # юнит-тесты
uv run pytest -m integration                    # тесты с PostgreSQL и Redis
uv run ruff check . && uv run ruff format .     # линтер и форматирование
uv run alembic revision --autogenerate -m "..." # новая миграция после правки моделей
```

## Структура

```
app/
  api/            HTTP/WebSocket: health, Telegram, виджет, оператор, админка, вход сотрудников
  core/           конфигурация, логирование
  db/             модели SQLAlchemy, сессии
  dialog/         оркестратор, намерения, FSM-сценарии
  rag/            индексация, поиск, реранк, генерация с цитатами
  llm/            клиент LLM
  integrations/   1С, расписание, helpdesk: интерфейсы + моки
  channels/       Telegram, веб-виджет
  operator/       очередь обращений, сотрудники и роли
  analytics/      признак «решён», метрики, обезличенная выгрузка
migrations/       Alembic
eval/             эталонный набор и оценка RAG
widget/           JS-виджет
docs/             ТЗ, заявка
```

## Интеграции

Пока вуз не дал доступы, 1С, расписание и helpdesk работают на моках с синтетическими данными
(500 профилей студентов). Переключение — `ERP_BACKEND`, `SCHEDULE_BACKEND`, `HELPDESK_BACKEND` в `.env`.

## Правила

Персональные данные не покидают контур вуза: никаких внешних LLM API.
Подробнее — ТЗ, раздел 4.8, и [CLAUDE.md](CLAUDE.md).
