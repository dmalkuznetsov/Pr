import os
import secrets

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.domain import ROOT
from app.main import create_app


@pytest.fixture
def database(tmp_path, monkeypatch):
    # Всегда отдельная БД. Настройки рабочего сервиса и пользователя не изменяются.
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("ADMIN_USERNAME", "tester")
    monkeypatch.setenv("ADMIN_PASSWORD", secrets.token_urlsafe(24))
    monkeypatch.setenv("JWT_SECRET", secrets.token_urlsafe(40))
    monkeypatch.setenv("TOKEN_TTL_MINUTES", "30")
    monkeypatch.setenv("RUB_PER_HOUR", "36")
    config = Config(str(ROOT / "alembic.ini"))
    command.upgrade(config, "head")
    return config


@pytest.fixture
def client(database):
    with TestClient(create_app()) as api:
        yield api


@pytest.fixture
def authorization(client):
    response = client.post(
        "/auth/token",
        data={
            "username": os.environ["ADMIN_USERNAME"],
            "password": os.environ["ADMIN_PASSWORD"],
        },
    )
    assert response.status_code == 200
    token = response.json()
    assert token["token_type"] == "bearer" and token["expires_in"] == 1800
    return {"Authorization": f"Bearer {token['access_token']}"}
