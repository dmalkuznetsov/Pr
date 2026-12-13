"""Идентификаторы API, обучающего скрипта и сохранённых моделей."""

from enum import StrEnum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
TOKEN = r"(?u)\b\w+\b"


class ModelID(StrEnum):
    BOW = "bow"
    TFIDF = "tfidf"
    W2V = "word2vec"
    NAVEC = "navec"
    TYPO = "bow_typo"
    REPHRASE = "bow_rephrase"
    BOTH = "bow_both"


class Label(StrEnum):
    TIME = "Время"
    PLACE = "Место"
    AMOUNT = "Количество"
    PERSON = "Участник"
    OTHER = "Другое"


class Split(StrEnum):
    VALID = "validation"
    TEST = "test"


class Metric(StrEnum):
    TOP_K = "top_k"
    RECALL = "recall_at_k"
    PRECISION = "precision_at_k"
    COVERAGE = "top_p_coverage"
    LENGTH = "mean_top_p_size"
    COST = "cost_per_request_rub"
