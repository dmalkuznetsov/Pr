from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api import auth, experiments, predictions, system
from app.config import Settings
from app.db.session import build_engine
from app.schemas import Error
from app.services.classifier import Registry
from app.services.experiments import seed_experiments


def create_app() -> FastAPI:
    settings = Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = build_engine(settings)
        try:
            app.state.engine = engine
            app.state.settings = settings
            app.state.registry = Registry()
            with Session(engine) as db:
                seed_experiments(db, app.state.registry, settings.rub_per_hour)
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="SberQuAD · Классификация вопросов",
        version="1.0.0",
        description=(
            "Начните с POST /forward. Введите русский вопрос и получите Top-k и Top-p. "
            "Для истории и запуска эксперимента нажмите **Authorize**, введите ADMIN_USERNAME "
            "и ADMIN_PASSWORD из .env. Swagger получит JWT через POST /auth/token."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(SQLAlchemyError)
    async def database_unavailable(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        return JSONResponse(
            status_code=503, content=Error(detail="Ошибка хранилища данных").model_dump()
        )

    for router in (system.router, auth.router, predictions.router, experiments.router):
        app.include_router(router)
    return app
