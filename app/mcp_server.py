"""Тонкий клиент FastAPI для инструментов из ноутбука. Транспорт MCP — stdio."""

import os

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from app.domain import Label, ModelID
from app.schemas import ModelInfo, PredictionRead

server = FastMCP("SberQuAD", log_level="WARNING")
API_URL = os.getenv("SBERQUAD_URL", "http://127.0.0.1:8000").rstrip("/")
ALIASES = {
    "BoW": ModelID.BOW,
    "Word2Vec": ModelID.W2V,
    "TF-IDF": ModelID.TFIDF,
    "Navec": ModelID.NAVEC,
    "BoW + опечатка": ModelID.TYPO,
    "BoW + перефразирование": ModelID.REPHRASE,
    "BoW + оба способа": ModelID.BOTH,
}


class ModelList(BaseModel):
    variants: list[str]


class Prediction(BaseModel):
    label: Label
    confidence: float
    probabilities: dict[Label, float]


class Batch(BaseModel):
    predictions: list[Prediction]


@server.tool()
def list_models() -> ModelList:
    """Список идентификаторов доступных моделей."""
    reply = httpx.get(f"{API_URL}/models", timeout=10)
    reply.raise_for_status()
    return ModelList(variants=[ModelInfo.model_validate(item).model for item in reply.json()])


def request_prediction(client: httpx.Client, question: str, variant: str) -> Prediction:
    name = ALIASES.get(variant, variant)
    reply = client.post("/forward", json={"question": question, "model": name, "k": 5})
    if reply.status_code in (400, 422):
        raise ValueError("Проверьте текст вопроса и идентификатор из list_models")
    reply.raise_for_status()
    result = PredictionRead.model_validate(reply.json())
    return Prediction(
        label=result.label,
        confidence=result.confidence,
        probabilities={item.label: item.probability for item in result.top_k},
    )


@server.tool()
def classify_question(question: str, variant: str = "BoW") -> Prediction:
    """Вернуть тип вопроса и вероятности пяти классов для расчёта Top-k и Top-p."""
    with httpx.Client(base_url=API_URL, timeout=15) as client:
        return request_prediction(client, question, variant)


@server.tool()
def classify_batch(questions: list[str], variant: str = "BoW") -> Batch:
    """Обработать список вопросов через HTTP, сохранив их порядок."""
    if not questions or any(not item.strip() for item in questions):
        raise ValueError("Нужен непустой список вопросов с текстом")
    with httpx.Client(base_url=API_URL, timeout=15) as client:
        return Batch(predictions=[request_prediction(client, q, variant) for q in questions])


if __name__ == "__main__":
    server.run(transport="stdio")
