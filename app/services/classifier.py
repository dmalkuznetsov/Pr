"""Переносимая логистическая регрессия. Для инференса достаточно NumPy."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from app.domain import ARTIFACTS, TOKEN, Label, ModelID


def tokens(text: str) -> list[str]:
    return re.findall(TOKEN, text.lower())


class Classifier:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as stored:
            self.classes = [Label(x) for x in stored["classes"].tolist()]
            self.vocabulary = {w: i for i, w in enumerate(stored["words"].tolist())}
            self.weights = stored["weights"]
            self.intercept = stored["intercept"]
            self.idf = stored.get("idf")
            self.vectors = stored.get("vectors")
        if self.classes != sorted(Label):
            raise ValueError(f"Некорректный порядок классов в {path.name}")

    def features(self, question: str) -> np.ndarray:
        ids = [self.vocabulary[w] for w in tokens(question) if w in self.vocabulary]
        row = np.zeros(self.weights.shape[1], dtype=np.float32)
        if not ids:
            return row
        if self.vectors is not None:
            row = self.vectors[ids].mean(axis=0)
        else:
            for index, count in Counter(ids).items():
                row[index] = count
            if self.idf is None:
                return row
            row *= self.idf
        norm = np.linalg.norm(row)
        return row / norm if norm else row

    def predict_proba(self, questions: list[str]) -> np.ndarray:
        matrix = np.stack([self.features(q) for q in questions])
        logits = matrix @ self.weights.T + self.intercept
        values = np.exp(logits - logits.max(axis=1, keepdims=True))
        return values / values.sum(axis=1, keepdims=True)


def ranking(proba: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает позиции классов и длину кратчайшего префикса массы >= p."""
    order = np.argsort(-proba, axis=1, kind="stable")
    sums = np.take_along_axis(proba, order, axis=1).cumsum(axis=1)
    sums[:, -1] = 1.0
    return order, (sums < p).sum(axis=1) + 1


class Registry:
    def __init__(self):
        info = json.loads((ARTIFACTS / "manifest.json").read_text(encoding="utf-8"))
        self.dataset_version = info["dataset_version"]
        self.version = info["model_version"]
        self.default = ModelID(info["selected"])
        results = ARTIFACTS / "evaluation.npz"
        if hashlib.sha256(results.read_bytes()).hexdigest() != info["evaluation_sha256"]:
            raise ValueError("Контрольная сумма результатов экспериментов не совпала с manifest.json")
        with np.load(results, allow_pickle=False) as archive:
            self.results = {key: archive[key] for key in archive.files}
        self.models: dict[ModelID, Classifier] = {}
        for name in ModelID:
            path = ARTIFACTS / f"{name}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"][name]:
                raise ValueError(f"Контрольная сумма {path.name} не совпала с manifest.json")
            self.models[name] = Classifier(path)
