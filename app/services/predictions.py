from time import perf_counter

from app.db.models import Prediction
from app.schemas import Candidate, PredictRequest
from app.services.classifier import Registry, ranking


def rubles(milliseconds: float, hourly_rate: float) -> float:
    return milliseconds * hourly_rate / 3_600_000


def predict(payload: PredictRequest, registry: Registry, hourly_rate: float) -> Prediction:
    name = payload.model or registry.default
    model = registry.models[name]
    start = perf_counter()
    proba = model.predict_proba([payload.question])
    order, sizes = ranking(proba, payload.p)
    elapsed = (perf_counter() - start) * 1000
    candidates = [Candidate(label=model.classes[i], probability=float(proba[0, i])) for i in order[0]]
    return Prediction(
        question=payload.question,
        model=name,
        model_version=registry.version,
        label=candidates[0].label,
        confidence=candidates[0].probability,
        k=payload.k,
        p=payload.p,
        top_k=[c.model_dump(mode="json") for c in candidates[: payload.k]],
        top_p=[c.model_dump(mode="json") for c in candidates[: sizes[0]]],
        inference_ms=elapsed,
        cost_per_request_rub=rubles(elapsed, hourly_rate),
    )
