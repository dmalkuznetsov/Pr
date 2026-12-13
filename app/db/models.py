from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    question: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(String(32), index=True)
    model_version: Mapped[str] = mapped_column(String(64))
    label: Mapped[str] = mapped_column(String(32), index=True)
    confidence: Mapped[float]
    k: Mapped[int]
    p: Mapped[float]
    top_k: Mapped[list[dict[str, str | float]]] = mapped_column(JSON)
    top_p: Mapped[list[dict[str, str | float]]] = mapped_column(JSON)
    inference_ms: Mapped[float]
    cost_per_request_rub: Mapped[float]


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    model: Mapped[str] = mapped_column(String(32), index=True)
    model_version: Mapped[str] = mapped_column(String(64))
    dataset_version: Mapped[str] = mapped_column(String(64))
    split: Mapped[str] = mapped_column(String(16), index=True)
    k: Mapped[int]
    p: Mapped[float]
    rub_per_hour: Mapped[float]
    status: Mapped[str] = mapped_column(String(16))
    seed_key: Mapped[str | None] = mapped_column(String(180), unique=True)
    metrics: Mapped[dict[str, float | int]] = mapped_column(JSON)
