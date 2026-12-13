import os
import time

import jwt
import pytest
from alembic import command
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect

from app.domain import ModelID
from app.main import create_app

QUESTION = "Где умер Рафаэль Санти?"


def test_info_health_and_openapi(client):
    info = client.get("/info")
    assert info.status_code == 200
    assert info.json()["default_model"] == "bow_typo"
    assert len(info.json()["classes"]) == 5
    assert client.get("/health").json() == {"status": "ok", "database": True, "loaded_models": 7}
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert (
        schema["components"]["securitySchemes"]["OAuth2PasswordBearer"]["flows"]["password"]["tokenUrl"]
        == "auth/token"
    )
    for path, method in [("/history", "delete"), ("/history", "get"), ("/experiments", "post")]:
        assert schema["paths"][path][method]["security"]
    assert client.get("/auth/token").status_code == 405


def test_invalid_requests_do_not_enter_history(client, authorization):
    for body in [
        {},
        {"question": " "},
        {"question": "Я" * 1501},
        {"question": 123},
        {"question": QUESTION, "k": 6},
        {"question": QUESTION, "p": 0},
        {"question": QUESTION, "model": "bad"},
        {"question": QUESTION, "typo": 2},
    ]:
        assert client.post("/forward", json=body).status_code == 422
    assert client.post("/forward", json={"question": "!!??"}).status_code == 400
    assert client.get("/history", headers=authorization).json()["total"] == 0
    assert client.get("/history?limit=0", headers=authorization).status_code == 422


def test_rejected_credentials_and_permissions(client):
    for path, method in [
        ("/history", "GET"),
        ("/history/1", "DELETE"),
        ("/history?confirm=true", "DELETE"),
        ("/experiments", "POST"),
    ]:
        assert client.request(method, path).status_code == 401
    assert (
        client.post("/auth/token", data={"username": "tester", "password": "wrong"}).status_code == 401
    )
    assert client.get("/history", headers={"Authorization": "Bearer broken"}).status_code == 401
    now = int(time.time())
    for name, lifetime, status in [("tester", -5, 401), ("guest", 60, 403)]:
        token = jwt.encode(
            {"iss": "sberquad-api", "sub": name, "iat": now - 30, "exp": now + lifetime},
            os.environ["JWT_SECRET"],
            algorithm="HS256",
        )
        assert (
            client.get("/history", headers={"Authorization": f"Bearer {token}"}).status_code == status
        )


def test_predict_history_delete(client, authorization):
    response = client.post("/forward", json={"question": f"  {QUESTION}  ", "k": 2, "p": 0.9})
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["question"] == QUESTION and prediction["model"] == "bow_typo"
    assert prediction["label"] == "Место"
    assert prediction["confidence"] == pytest.approx(0.82982437, abs=1e-6)
    assert len(prediction["top_k"]) == 2
    assert prediction["top_k"][0]["label"] == prediction["label"]
    probs = [x["probability"] for x in prediction["top_p"]]
    assert sum(probs[:-1]) < 0.90 <= sum(probs)
    assert prediction["cost_per_request_rub"] == pytest.approx(
        prediction["inference_ms"] * 36 / 3_600_000
    )
    url = f"/history/{prediction['id']}"
    assert client.get(url, headers=authorization).json() == prediction
    assert client.delete(url, headers=authorization).json() == {"deleted": 1}
    assert client.get(url, headers=authorization).status_code == 404
    assert client.delete(url, headers=authorization).status_code == 404


def test_models_filters_and_pagination(client, authorization):
    models = client.get("/models").json()
    assert {row["model"] for row in models} == set(ModelID)
    for name in ModelID:
        item = client.post("/forward", json={"model": name, "question": QUESTION, "k": 5, "p": 1})
        assert item.status_code == 200
        assert item.json()["model"] == name
        values = [x["probability"] for x in item.json()["top_k"]]
        assert sum(values) == pytest.approx(1.0) and values == sorted(values, reverse=True)
    first = client.get("/history?limit=2", headers=authorization).json()
    second = client.get("/history?limit=2&offset=2", headers=authorization).json()
    assert first["total"] == second["total"] == 7
    assert first["items"][-1]["id"] > second["items"][0]["id"]
    page = client.get(
        "/history", params={"model": "bow_typo", "label": "Место"}, headers=authorization
    ).json()
    assert page["total"] == 1 and page["items"][0]["model"] == "bow_typo"
    assert client.delete("/history", headers=authorization).status_code == 400
    assert client.delete("/history?confirm=true", headers=authorization).json()["deleted"] == 7
    assert client.get("/history", headers=authorization).json()["total"] == 0


def test_experiment_runs_and_comparison(client, authorization):
    page = client.get("/experiments?split=validation&limit=2&offset=1").json()
    assert page["total"] == 7 and len(page["items"]) == 2
    assert all(r["split"] == "validation" for r in page["items"])
    assert client.get("/experiments/999999/metrics").status_code == 404
    created = client.post(
        "/experiments",
        headers=authorization,
        json={"model": "bow_typo", "split": "test", "k": 2, "p": 0.9},
    )
    assert created.status_code == 201
    run = created.json()
    assert client.get(f"/experiments/{run['id']}/metrics").json() == run
    metrics = run["metrics"]
    assert metrics["questions"] == 286
    assert metrics["hits_at_k"] == 267 and metrics["top_p_hits"] == 277
    assert metrics["top_k"] == metrics["recall_at_k"] == pytest.approx(267 / 286)
    assert metrics["precision_at_k"] == pytest.approx(267 / 572)
    assert metrics["mean_top_p_size"] == pytest.approx(564 / 286)
    assert (
        client.post(
            "/experiments", headers=authorization, json={"model": "navec", "split": "test"}
        ).status_code
        == 400
    )
    assert client.get("/models/compare?metric=unknown").status_code == 422
    table = client.get("/models/compare").json()
    assert table["rows"][0]["model"] == "bow_typo"
    assert table["rows"][0]["value"] == pytest.approx(269 / 285)
    assert len(table["rows"]) == 7
    table = client.get("/models/compare?split=test&metric=cost_per_request_rub").json()
    assert table["direction"] == "asc" and len(table["rows"]) == 2
    assert run["id"] in [row["experiment_id"] for row in table["rows"]]
    for _ in range(2):
        fresh = client.post(
            "/experiments", headers=authorization, json={"model": "navec", "k": 3, "p": 0.8}
        ).json()
    filtered = client.get("/models/compare?k=3&p=0.8").json()["rows"]
    assert len(filtered) == 1 and filtered[0]["experiment_id"] == fresh["id"]
    assert filtered[0]["value"] == pytest.approx(278 / 285)


def test_restart_does_not_duplicate_baseline(database):
    with TestClient(create_app()) as client:
        client.post("/forward", json={"question": QUESTION})
        assert client.get("/experiments").json()["total"] == 9
    with TestClient(create_app()) as client:
        assert client.get("/experiments").json()["total"] == 9
        login = client.post(
            "/auth/token", data={"username": "tester", "password": os.environ["ADMIN_PASSWORD"]}
        )
        auth = {"Authorization": "Bearer " + login.json()["access_token"]}
        assert client.get("/history", headers=auth).json()["total"] == 1


def test_migration_round_trip(database):
    engine = create_engine(os.environ["DATABASE_URL"])
    command.downgrade(database, "base")
    assert "predictions" not in inspect(engine).get_table_names()
    command.upgrade(database, "head")
    assert {"predictions", "experiments"} <= set(inspect(engine).get_table_names())
    command.check(database)
    engine.dispose()
