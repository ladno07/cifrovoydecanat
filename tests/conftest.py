import os

# Тесты не должны зависеть от локального .env разработчика
os.environ.setdefault("APP_ENV", "test")
os.environ["TELEGRAM_BOT_TOKEN"] = ""
