from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: SecretStr = SecretStr("sqlite:///./sberquad.db")
    admin_username: str = Field(default="admin", min_length=1, max_length=80)
    admin_password: SecretStr = Field(min_length=12)
    jwt_secret: SecretStr = Field(min_length=32)
    token_ttl_minutes: int = Field(default=30, ge=1, le=1440)
    rub_per_hour: float = Field(default=36.0, ge=0, allow_inf_nan=False)

    @field_validator("admin_password", "jwt_secret")
    @classmethod
    def validate_secret(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("Сгенерируйте секреты командой python scripts/setup_env.py")
        return value
