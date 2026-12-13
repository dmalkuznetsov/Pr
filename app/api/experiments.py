from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select

from app.api.auth import UNAUTHORIZED, require_admin
from app.api.dependencies import Config, Limit, Models, Offset
from app.db.models import Experiment
from app.db.session import Database
from app.domain import Metric, ModelID, Split
from app.schemas import (
    Comparison,
    Error,
    ExperimentRead,
    ExperimentRequest,
    ExperimentResult,
    K,
    P,
    Page,
)
from app.services.experiments import compare, evaluate

router = APIRouter(tags=["Эксперименты"])


@router.get("/experiments", summary="Список запусков с параметрами и версиями")
def list_experiments(
    db: Database,
    model: ModelID | None = None,
    split: Split | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> Page[ExperimentRead]:
    query = select(Experiment)
    if model is not None:
        query = query.where(Experiment.model == model)
    if split is not None:
        query = query.where(Experiment.split == split)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    runs = db.scalars(query.order_by(Experiment.id.desc()).offset(offset).limit(limit))
    return Page[ExperimentRead](
        items=[ExperimentRead.model_validate(row) for row in runs],
        total=total,
        offset=offset,
        limit=limit,
    )


@router.get(
    "/experiments/{id}/metrics", summary="Метрики одного запуска", responses={404: {"model": Error}}
)
def get_metrics(id: int, db: Database) -> ExperimentResult:
    run = db.get(Experiment, id)
    if run is None:
        raise HTTPException(404, "Эксперимент не найден")
    return ExperimentResult.model_validate(run)


@router.post(
    "/experiments",
    summary="Оценить выбранную модель и сохранить метрики",
    status_code=201,
    dependencies=[Depends(require_admin)],
    responses={**UNAUTHORIZED, 400: {"model": Error}},
)
def run_experiment(
    payload: ExperimentRequest, db: Database, models: Models, config: Config
) -> ExperimentResult:
    """Синхронно пересчитывает метрики по агрегатам прогнозов для заданных k и p. Test доступен для выбранной модели и контрольного BoW."""
    if payload.split == Split.TEST and payload.model not in (models.default, ModelID.BOW):
        raise HTTPException(400, "Для сравнения остальных моделей используйте validation")
    row = evaluate(payload, models, config.rub_per_hour)
    db.add(row)
    db.flush()
    result = ExperimentResult.model_validate(row)
    db.commit()
    return result


@router.get("/models/compare", summary="Сравнить последние сопоставимые запуски")
def compare_models(
    db: Database,
    models: Models,
    config: Config,
    metric: Metric = Metric.TOP_K,
    split: Split = Split.VALID,
    k: K = 2,
    p: P = 0.90,
) -> Comparison:
    """Для каждой модели берётся последний запуск с теми же данными, версией, k, p и тарифом."""
    return compare(db, models, metric, split, k, p, config.rub_per_hour)
