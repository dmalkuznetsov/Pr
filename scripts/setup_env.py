"""Создать локальный .env, сохранив существующие настройки при повторном запуске."""

import os
import secrets
from pathlib import Path

root = Path(__file__).resolve().parents[1]
contents = (root / ".env.example").read_text(encoding="utf-8")
for field in ("JWT_SECRET", "ADMIN_PASSWORD", "POSTGRES_PASSWORD"):
    contents = contents.replace(f"{field}=\n", f"{field}={secrets.token_urlsafe(36)}\n")
try:
    descriptor = os.open(root / ".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
except FileExistsError:
    print("Существующий .env сохранён.")
else:
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(contents)
    print("Файл .env создан. Данные для Swagger находятся в ADMIN_USERNAME и ADMIN_PASSWORD.")
