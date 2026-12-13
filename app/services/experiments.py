import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Experiment
from app.domain import Metric, ModelID, Split
from app.schemas import Comparison, ComparisonRow, ExperimentRequest, Metrics
from app.services.classifier import Registry
from app.services.predictions import rubles


def evaluate(params: ExperimentRequest, registry: Registry, hourly_rate: float) -> Experiment:
    # Агрегаты для произвольных k и p. Связь между вопросами и прогнозами не сохраняется.
    prefix = f"{params.model}_{params.split}"
    results = registry.results
    hit_counts = results[f"{prefix}_hits"]
    n = int(hit_counts[-1])
    hits = int(hit_counts[params.k - 1])
    # Эталон включён, пока суммарная масса перед ним строго меньше p.
    covered = int(np.searchsorted(results[f"{prefix}_before"], params.p, side="left"))
    # Для каждого вопроса нужен первый кандидат и ещё один на каждую пройденную границу.
    extra = int(np.searchsorted(results[f"{prefix}_cuts"], params.p, side="left"))
    ms = float(results[f"{prefix}_ms"])
    metrics = Metrics(
        questions=n,
        hits_at_k=hits,
        top_k=hits / n,
        recall_at_k=hits / n,
        precision_at_k=hits / (n * params.k),
        top_p_hits=covered,
        top_p_coverage=covered / n,
        mean_top_p_size=1 + extra / n,
        mean_inference_ms=ms,
        cost_per_request_rub=rubles(ms, hourly_rate),
    )
    return Experiment(
        model=params.model,
        model_version=registry.version,
        dataset_version=registry.dataset_version,
        split=params.split,
        k=params.k,
        p=params.p,
        rub_per_hour=hourly_rate,
        metrics=metrics.model_dump(),
        status="completed",
    )


def seed_experiments(db: Session, registry: Registry, hourly_rate: float) -> None:
    plans = [(name, Split.VALID) for name in ModelID]
    plans.extend((name, Split.TEST) for name in dict.fromkeys([registry.default, ModelID.BOW]))
    for name, split in plans:
        key = f"{registry.dataset_version}/{registry.version}/{name}/{split}/{hourly_rate}"
        query = select(Experiment.id).where(Experiment.seed_key == key)
        if db.scalar(query) is not None:
            continue
        row = evaluate(ExperimentRequest(model=name, split=split), registry, hourly_rate)
        row.seed_key = key
        db.add(row)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            # Другой экземпляр приложения мог вставить тот же базовый запуск.
            if db.scalar(query) is None:
                raise


def compare(
    db: Session, registry: Registry, metric: Metric, split: Split, k: int, p: float, hourly_rate: float
) -> Comparison:
    query = (
        select(Experiment)
        .where(
            Experiment.dataset_version == registry.dataset_version,
            Experiment.model_version == registry.version,
            Experiment.split == split,
            Experiment.k == k,
            Experiment.p == p,
            Experiment.rub_per_hour == hourly_rate,
        )
        .order_by(Experiment.id.desc())
    )
    latest: dict[str, ComparisonRow] = {}
    for run in db.scalars(query):
        if run.model not in latest:
            latest[run.model] = ComparisonRow(
                model=ModelID(run.model), experiment_id=run.id, value=run.metrics[metric.value]
            )
    minimize = metric in (Metric.COST, Metric.LENGTH)
    rows = sorted(latest.values(), key=lambda row: (row.value if minimize else -row.value, row.model))
    return Comparison(
        metric=metric, split=split, k=k, p=p, rows=rows, direction="asc" if minimize else "desc"
    )
