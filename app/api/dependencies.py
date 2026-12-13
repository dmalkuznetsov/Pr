from typing import Annotated

from fastapi import Depends, Query, Request

from app.config import Settings
from app.services.classifier import Registry


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_models(request: Request) -> Registry:
    return request.app.state.registry


Config = Annotated[Settings, Depends(get_settings)]
Models = Annotated[Registry, Depends(get_models)]
Limit = Annotated[int, Query(ge=1, le=100, description="Число записей на странице")]
Offset = Annotated[int, Query(ge=0, le=10_000_000, description="Сколько записей пропустить")]
