# Цифровой деканат

Руководитель: Тишина Наталья

Разработчики: Музафаров Тимур, Романов Даниил, Росляков Максим

Чат-бот первой линии поддержки студентов: заказ справок, расписание, ответы по регламентам вуза
(RAG на локальной LLM) и передача сложных обращений сотруднику.

Требования — [техническое задание](docs/ТЗ_Цифровой_деканат.pdf) (ГОСТ 19.201-78).

## Стек

Python 3.12 · FastAPI · PostgreSQL 16 + pgvector · Redis 7 · sentence-transformers (BGE-M3, bge-reranker-v2-m3, CPU) · aiogram 3 ·
LLM через OpenAI-совместимый API (dev — Ollama, prod — vLLM) · VK Bots Long Poll · Docker Compose.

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

## Бот ВК с документами и расписанием ОГУ

1. В управлении сообществом ВК включите **Сообщения сообщества**. Откройте **Сообщения →
   Настройки для бота → Возможности ботов**, выберите **Включены** и сохраните настройки.
   Эта настройка нужна для кнопок. При ошибке ВК 912 приложение повторит отправку текстом.
   В разделе **Работа с API**
   создайте ключ доступа сообщества с правами на сообщения. На вкладке **Long Poll API**
   включите Long Poll и тип события **Входящее сообщение** (`message_new`).
   Бот отвечает в личных сообщениях сообщества. Для Long Poll достаточно исходящего
   HTTPS-доступа с сервера до ВК. Callback API, домен и открытый входящий порт не нужны.
2. Скопируйте `.env.example` в `.env` и настройте значения ниже. ID сообщества — число без знака.
   Ключ храните в `.env`, этот файл исключён из Git.

   ```dotenv
   VK_GROUP_ID=123456789
   VK_GROUP_TOKEN=ключ_доступа_сообщества
   SCHEDULE_BACKEND=osu
   RAG_ENABLED=true
   DEKANAT_BIND_HOST=127.0.0.1
   ```

3. На Windows запустите Docker Desktop и Ollama. В корне проекта выполните:

   ```powershell
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   docker compose up -d --build --wait
   docker compose exec app python -m app.cli kb-import-osu
   docker compose logs -f app
   ```

   На Linux-сервере с NVIDIA можно использовать контейнер Ollama. В `.env` задайте
   `LLM_BASE_URL_DOCKER=http://ollama:11434/v1` и выполните:

   ```bash
   docker compose --profile llm up -d --build --wait
   docker compose exec ollama ollama pull qwen3:4b-instruct-2507-q4_K_M
   docker compose exec app python -m app.cli kb-import-osu
   ```

   Если модель работает на отдельном сервере в контуре вуза, задайте его
   OpenAI-совместимый адрес в `LLM_BASE_URL_DOCKER`, а имя модели в `LLM_MODEL`.
   Держите один экземпляр backend на одно сообщество ВК.

4. На [странице готовности](http://localhost:8000/health/ready) проверьте `db`, `redis` и
   `llm`. В логах приложения появится `VK Long Poll подключён`. Напишите сообществу
   «Какие документы нужны для материальной поддержки, если мои родители — пенсионеры?»
   или напишите «Какое завтра расписание у группы 26БИ(б)ИСБА?». Если период или группа
   пропущены, бот запросит недостающие данные.

Обычный импорт загружает [положение о материальной поддержке](https://www.osu.ru/doc/2619)
и опубликованные приложения, в том числе перечень категорий и бланк заявления.
Поддерживаются HTML, PDF с текстовым слоем, DOCX и DOC. LibreOffice в контейнере
преобразует DOC в DOCX с сохранением таблиц. При нативном запуске для этой команды
установите LibreOffice и добавьте `soffice` в PATH.

```bash
docker compose exec app python -m app.cli kb-import-osu --social
docker compose exec app python -m app.cli kb-import-osu https://www.osu.ru/doc/4745
docker compose exec app python -m app.cli kb-import-osu --section https://www.osu.ru/doc/626
docker compose exec app python -m app.cli kb-import-osu --student-docs
docker compose exec app python -m app.cli kb-import-osu --university-docs
```

Варианты позволяют импортировать один документ, выбранный раздел или сразу учебный
и социальный разделы (`--student-docs`). Команда `--university-docs` расширяет импорт
на правила приёма в ОГУ, ВУЦ, аттестацию и другие официальные разделы для студентов.
Она сохраняет ссылки на страницы и сами файлы. Бот ищет ответы в проиндексированных
документах. Для вопросов о поступлении, ВУЦ и пересдачах при слабом совпадении он
просит уточнение и даёт ссылку на профильный раздел.
Повторный запуск проверяет опубликованные версии, сохраняет новые
редакции и пропускает уже проиндексированное содержимое. Ответ включает название документа,
пункт или страницу при наличии, путь по сайту и URL. Расписание запрашивается из
[формы ОГУ](https://www.osu.ru/pages/schedule/) по шифру группы и кэшируется в Redis
на срок до 15 минут. 1С, helpdesk и вход студента по-прежнему используют тестовые интеграции.

## Разработка

### Диагностика сообщений ВК

Посмотрите список пользователей и последние ID входящих сообщений выбранного пользователя.

```powershell
docker compose exec app python -m app.cli vk-users
docker compose exec app python -m app.cli vk-messages 123456789
docker compose exec app python -m app.cli vk-show 123456789 42
```

Запустите наблюдение за следующим сообщением и затем напишите боту в ВК.

```powershell
docker compose exec app python -m app.cli vk-watch 123456789
```

Если ID сообщения уже известен, передайте его вторым аргументом. К запросу в работе
можно подключиться с текущего этапа.

```powershell
docker compose exec app python -m app.cli vk-watch 123456789 42 --timeout 300
```

Терминал показывает этапы обработки, доступные фрагменты ответа LLM и готовый текст
перед отправкой. Команда \`vk-show\` показывает исходное сообщение, подготовленный
ответ и статус отправки. Эти записи хранятся в Redis до суток. Список последних
50 ID хранится сутки, а поток наблюдения — до 10 минут после последнего события.
Команды доступны из локального контейнера приложения.
Чтобы отключить диагностику, задайте в \`.env\` \`VK_DIAGNOSTICS_ENABLED=false\`
и пересоздайте контейнер приложения.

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
  channels/       Telegram, ВК, веб-виджет
  operator/       очередь обращений, сотрудники и роли
  analytics/      признак «решён», метрики, обезличенная выгрузка
migrations/       Alembic
eval/             эталонный набор и оценка RAG
docs/             ТЗ, заявка
```

## Интеграции

1С и helpdesk работают на моках с синтетическими данными (500 профилей студентов).
Для расписания доступны мок и публичный сайт ОГУ. Настройки находятся в `.env`
в переменных `ERP_BACKEND`, `SCHEDULE_BACKEND` и `HELPDESK_BACKEND`.

## Правила

Персональные данные не покидают контур вуза: никаких внешних LLM API.
Подробнее — ТЗ, раздел 4.8.
