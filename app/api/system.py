from fastapi import APIRouter, Response
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import Config, Models
from app.db.models import Experiment, Prediction
from app.db.session import Database
from app.domain import Label, ModelID
from app.schemas import ModelInfo, Readiness, ServiceInfo

router = APIRouter(tags=["Сервис"])
DESCRIPTIONS = {
    ModelID.BOW: "Bag of Words, до 4000 токенов",
    ModelID.TFIDF: "TF-IDF на том же словаре",
    ModelID.W2V: "Word2Vec, среднее векторов размерности 64",
    ModelID.NAVEC: "Navec, 300 координат, словарь ограничен словами выборки",
    ModelID.TYPO: "BoW с опечатками на обучении",
    ModelID.REPHRASE: "BoW с перефразированием на обучении",
    ModelID.BOTH: "BoW с перефразированием и опечатками на обучении",
}


@router.get("/info", summary="Назначение, классы и версии")
def info(models: Models, config: Config) -> ServiceInfo:
    return ServiceInfo(
        title="SberQuAD • Тип вопроса",
        purpose="По тексту русского вопроса определить, какую информацию запрашивает автор.",
        algorithm="Многоклассовая логистическая регрессия, SberQuAD, 5 типов вопросов",
        default_model=models.default,
        classes=list(Label),
        rub_per_hour=config.rub_per_hour,
        model_version=models.version,
        dataset_version=models.dataset_version,
    )


@router.get(
    "/health", summary="Проверить таблицы и загрузку весов", responses={503: {"model": Readiness}}
)
def health(db: Database, models: Models, response: Response) -> Readiness:
    connected = True
    try:
        db.execute(select(Prediction.id).limit(1))
        db.execute(select(Experiment.id).limit(1))
    except SQLAlchemyError:
        connected = False
    ready = connected and len(models.models) == len(ModelID)
    if not ready:
        response.status_code = 503
    return Readiness(
        status="ok" if ready else "unavailable", database=connected, loaded_models=len(models.models)
    )


@router.get("/models", summary="Варианты кодирования и аугментации")
def models_list(models: Models) -> list[ModelInfo]:
    return [
        ModelInfo(
            model=key,
            version=models.version,
            description=DESCRIPTIONS[key],
            is_default=key == models.default,
        )
        for key in models.models
    ]
