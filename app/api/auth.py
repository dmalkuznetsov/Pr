import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

from app.api.dependencies import Config
from app.schemas import Error, Token

router = APIRouter(tags=["Авторизация"])
oauth2 = OAuth2PasswordBearer(tokenUrl="auth/token", description="Учётная запись из .env")
ISSUER = "sberquad-api"
UNAUTHORIZED = {401: {"model": Error, "description": "Требуется действующий токен администратора"}}


def unauthorized() -> HTTPException:
    return HTTPException(
        401, "Неверные учётные данные или токен", headers={"WWW-Authenticate": "Bearer"}
    )


@router.post("/auth/token", summary="Получить JWT", responses={401: {"model": Error}})
def issue_token(form: Annotated[OAuth2PasswordRequestForm, Depends()], config: Config) -> Token:
    username_ok = secrets.compare_digest(form.username.encode(), config.admin_username.encode())
    password_ok = secrets.compare_digest(
        form.password.encode(), config.admin_password.get_secret_value().encode()
    )
    if not (username_ok and password_ok):
        raise unauthorized()
    now = datetime.now(UTC)
    lifetime = timedelta(minutes=config.token_ttl_minutes)
    token = jwt.encode(
        {"sub": config.admin_username, "iss": ISSUER, "iat": now, "exp": now + lifetime},
        config.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    return Token(access_token=token, expires_in=int(lifetime.total_seconds()))


def require_admin(token: Annotated[str, Depends(oauth2)], config: Config) -> None:
    try:
        payload = jwt.decode(
            token,
            config.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            issuer=ISSUER,
            options={"require": ["iss", "sub", "exp", "iat"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized() from exc
    if payload["sub"] != config.admin_username:
        raise HTTPException(403, "Недостаточно прав")
