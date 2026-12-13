"""Журнал предсказаний и результаты проверок моделей."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("question", sa.Text, nullable=False),
        sa.Column("model", sa.String(32), nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("label", sa.String(32), nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("k", sa.Integer, nullable=False),
        sa.Column("p", sa.Float, nullable=False),
        sa.Column("top_k", sa.JSON, nullable=False),
        sa.Column("top_p", sa.JSON, nullable=False),
        sa.Column("inference_ms", sa.Float, nullable=False),
        sa.Column("cost_per_request_rub", sa.Float, nullable=False),
    )
    op.create_index("ix_predictions_model", "predictions", ["model"])
    op.create_index("ix_predictions_label", "predictions", ["label"])
    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model", sa.String(32), nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("dataset_version", sa.String(64), nullable=False),
        sa.Column("split", sa.String(16), nullable=False),
        sa.Column("k", sa.Integer, nullable=False),
        sa.Column("p", sa.Float, nullable=False),
        sa.Column("rub_per_hour", sa.Float, nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("seed_key", sa.String(180), unique=True),
        sa.Column("metrics", sa.JSON, nullable=False),
    )
    op.create_index("ix_experiments_model", "experiments", ["model"])
    op.create_index("ix_experiments_split", "experiments", ["split"])


def downgrade() -> None:
    op.drop_table("experiments")
    op.drop_table("predictions")
