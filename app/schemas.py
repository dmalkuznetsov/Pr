from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.domain import Label, Metric, ModelID, Split

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
K = Annotated[int, Field(ge=1, le=5, description="Количество предложенных классов")]
P = Annotated[float, Field(gt=0, le=1, description="Порог суммарной вероятности Top-p")]


class Error(BaseModel):
    detail: str


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Время жизни в секундах")


class ServiceInfo(BaseModel):
    title: str
    purpose: str
    algorithm: str
    default_model: ModelID
    model_version: str
    dataset_version: str
    classes: list[Label]
    rub_per_hour: float


class Readiness(BaseModel):
    status: Literal["ok", "unavailable"]
    database: bool
    loaded_models: int


class ModelInfo(BaseModel):
    model: ModelID
    version: str
    description: str
    is_default: bool


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question = Field(
        description="Вопрос на русском языке", examples=["Где умер Рафаэль Санти?"]
    )
    model: ModelID | None = Field(default=None, description="По умолчанию победитель на validation")
    k: K = 2
    p: P = 0.90


class Candidate(BaseModel):
    label: Label
    probability: float = Field(ge=0, le=1)


class Stored(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime
    model: ModelID
    model_version: str
    k: K
    p: P

    @field_validator("created_at")
    @classmethod
    def utc_datetime(cls, value: datetime) -> datetime:
        # SQLite возвращает naive datetime, записи приложения всегда создаются в UTC.
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class PredictionRead(Stored):
    question: str
    label: Label
    confidence: float
    top_k: list[Candidate]
    top_p: list[Candidate]
    inference_ms: float = Field(description="Время кодирования, классификации и ранжирования")
    cost_per_request_rub: float = Field(
        description="Оценка стоимости вычисления одного прогноза в рублях"
    )


class ExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: ModelID
    split: Split = Split.VALID
    k: K = 2
    p: P = 0.90


class ExperimentRead(Stored):
    dataset_version: str
    split: Split
    rub_per_hour: float
    status: Literal["completed"]


class Metrics(BaseModel):
    questions: int
    hits_at_k: int
    top_k: float
    recall_at_k: float
    precision_at_k: float
    top_p_hits: int
    top_p_coverage: float
    mean_top_p_size: float
    mean_inference_ms: float
    cost_per_request_rub: float


class ExperimentResult(ExperimentRead):
    metrics: Metrics


class ComparisonRow(BaseModel):
    model: ModelID
    experiment_id: int
    value: float


class Comparison(BaseModel):
    metric: Metric
    split: Split
    k: K
    p: P
    direction: Literal["asc", "desc"]
    rows: list[ComparisonRow]


class Page[T](BaseModel):
    total: int
    limit: int
    offset: int
    items: list[T]


class Deleted(BaseModel):
    deleted: int
