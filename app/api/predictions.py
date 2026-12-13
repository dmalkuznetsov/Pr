import re

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import delete, func, select

from app.api.auth import UNAUTHORIZED, require_admin
from app.api.dependencies import Config, Limit, Models, Offset
from app.db.models import Prediction
from app.db.session import Database
from app.domain import TOKEN, Label, ModelID
from app.schemas import Deleted, Error, Page, PredictionRead, PredictRequest
from app.services.predictions import predict

router = APIRouter()
history = APIRouter(
    prefix="/history",
    tags=["История"],
    dependencies=[Depends(require_admin)],
    responses=UNAUTHORIZED,
)


@router.post(
    "/forward",
    tags=["Классификация"],
    summary="Определить тип вопроса и записать прогноз",
    responses={400: {"model": Error, "description": "В тексте нет слов или чисел"}},
)
def forward(payload: PredictRequest, db: Database, models: Models, config: Config) -> PredictionRead:
    """Вернуть лучший класс, первые k кандидатов и минимальный список с суммой вероятностей ≥ p."""
    if not re.search(TOKEN, payload.question):
        raise HTTPException(400, "Введите вопрос со словами или числами")
    result = predict(payload, models, config.rub_per_hour)
    db.add(result)
    db.flush()
    response = PredictionRead.model_validate(result)
    db.commit()
    return response


@history.get("", summary="Получить историю с фильтрами, новые записи первыми")
def list_history(
    db: Database,
    model: ModelID | None = None,
    label: Label | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> Page[PredictionRead]:
    query = select(Prediction)
    if model is not None:
        query = query.where(Prediction.model == model)
    if label is not None:
        query = query.where(Prediction.label == label)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    records = db.scalars(query.order_by(Prediction.id.desc()).offset(offset).limit(limit))
    return Page[PredictionRead](
        items=[PredictionRead.model_validate(row) for row in records],
        total=total,
        offset=offset,
        limit=limit,
    )


@history.get("/{id}", summary="Найти запись по ID", responses={404: {"model": Error}})
def history_item(id: int, db: Database) -> PredictionRead:
    item = db.get(Prediction, id)
    if item is None:
        raise HTTPException(404, "Предсказание не найдено")
    return PredictionRead.model_validate(item)


@history.delete("/{id}", summary="Удалить один прогноз", responses={404: {"model": Error}})
def delete_item(id: int, db: Database) -> Deleted:
    removed = db.scalar(delete(Prediction).where(Prediction.id == id).returning(Prediction.id))
    if removed is None:
        raise HTTPException(404, "Предсказание не найдено")
    db.commit()
    return Deleted(deleted=1)


@history.delete(
    "", summary="Очистить историю с явным подтверждением", responses={400: {"model": Error}}
)
def clear_history(
    db: Database, confirm: bool = Query(False, description="Подтвердите удаление всех записей")
) -> Deleted:
    if not confirm:
        raise HTTPException(400, "Для очистки укажите confirm=true")
    result = db.execute(delete(Prediction))
    db.commit()
    return Deleted(deleted=result.rowcount)


router.include_router(history)
