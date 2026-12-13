import os
from logging import INFO, basicConfig, getLogger

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import create_engine, pool

from app.db.models import Base

basicConfig()
getLogger("alembic").setLevel(INFO)
load_dotenv(".env")
url = os.getenv("DATABASE_URL", "sqlite:///./sberquad.db")

if context.is_offline_mode():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(url, poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()
