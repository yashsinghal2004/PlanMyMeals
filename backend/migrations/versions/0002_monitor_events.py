"""monitor_events: scalar quality signals for drift detection

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("monitor_events"):
        return
    op.create_table(
        "monitor_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("signal", sa.String(length=24), nullable=False),
        sa.Column("value", sa.Float(), nullable=True),
        sa.Column("label", sa.String(length=40), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("monitor_events", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_monitor_events_created_at"), ["created_at"], unique=False)
        batch_op.create_index(batch_op.f("ix_monitor_events_signal"), ["signal"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("monitor_events", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_monitor_events_signal"))
        batch_op.drop_index(batch_op.f("ix_monitor_events_created_at"))

    op.drop_table("monitor_events")
