"""user account status (status, status_changed_at)

Revision ID: c4d8e2f6a913
Revises: a7c3e9d1b5f2
Create Date: 2026-12-01 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c4d8e2f6a913'
down_revision: Union[str, Sequence[str], None] = 'a7c3e9d1b5f2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # server_default: every existing user becomes "active".
    op.add_column(
        'users',
        sa.Column('status', sa.String(length=20), nullable=False, server_default='active'),
    )
    op.add_column('users', sa.Column('status_changed_at', sa.DateTime(timezone=True), nullable=True))
    op.create_index('ix_users_status', 'users', ['status'])
    op.create_check_constraint('ck_users_status', 'users', "status IN ('active', 'deactivated')")


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint('ck_users_status', 'users', type_='check')
    op.drop_index('ix_users_status', table_name='users')
    op.drop_column('users', 'status_changed_at')
    op.drop_column('users', 'status')
