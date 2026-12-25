"""actions, write receipts, clarifications and feedback

Revision ID: 0003
Revises: 0002

Additive only: no existing table or row is touched.
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def _user_fk() -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(["user_id"], ["users.id"])


def upgrade() -> None:
    existing = set(sa.inspect(op.get_bind()).get_table_names())
    if "actions" not in existing:
        op.create_table(
            "actions",
            sa.Column("user_id", sa.String(length=32), nullable=False),
            sa.Column("action_id", sa.String(length=80), nullable=False),
            sa.Column("fingerprint", sa.String(length=64), nullable=False),
            sa.Column("status", sa.String(length=12), nullable=False),
            sa.Column("conversation_id", sa.String(length=32), nullable=True),
            sa.Column("outcome", sa.JSON(), nullable=True),
            sa.Column("lease_until", sa.DateTime(timezone=True), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            _user_fk(),
            sa.PrimaryKeyConstraint("user_id", "action_id"),
        )
    if "write_receipts" not in existing:
        op.create_table(
            "write_receipts",
            sa.Column("user_id", sa.String(length=32), nullable=False),
            sa.Column("op_key", sa.String(length=160), nullable=False),
            sa.Column("action_id", sa.String(length=80), nullable=True),
            sa.Column("kind", sa.String(length=12), nullable=False),
            sa.Column("fingerprint", sa.String(length=64), nullable=False),
            sa.Column("result", sa.JSON(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            _user_fk(),
            sa.PrimaryKeyConstraint("user_id", "op_key"),
        )
        op.create_index("ix_write_receipts_action_id", "write_receipts", ["action_id"])
    if "clarifications" not in existing:
        op.create_table(
            "clarifications",
            sa.Column("id", sa.String(length=32), nullable=False),
            sa.Column("user_id", sa.String(length=32), nullable=False),
            sa.Column("conversation_id", sa.String(length=32), nullable=False),
            sa.Column("action_id", sa.String(length=80), nullable=True),
            sa.Column("status", sa.String(length=12), nullable=False),
            sa.Column("position", sa.Integer(), nullable=False),
            sa.Column("queue", sa.JSON(), nullable=False),
            sa.Column("log_date", sa.Date(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            _user_fk(),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_clarifications_user_id", "clarifications", ["user_id"])
    if "feedback" not in existing:
        op.create_table(
            "feedback",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.String(length=32), nullable=False),
            sa.Column("conversation_id", sa.String(length=32), nullable=False),
            sa.Column("rating", sa.String(length=4), nullable=False),
            sa.Column("reason", sa.String(length=16), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            _user_fk(),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_feedback_user_id", "feedback", ["user_id"])
        op.create_index("ix_feedback_conversation_id", "feedback", ["conversation_id"])


def downgrade() -> None:
    for table in ("feedback", "clarifications", "write_receipts", "actions"):
        op.drop_table(table)
