"""users: deactivated_at + delete_after (My account → Deactivate / Delete account)

Revision ID: a9c3e5f7b2d4
Revises: f2a6b8c4d1e7
Create Date: 2026-11-27 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a9c3e5f7b2d4'
down_revision: Union[str, Sequence[str], None] = 'f2a6b8c4d1e7'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('users', sa.Column('deactivated_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('users', sa.Column('delete_after', sa.DateTime(timezone=True), nullable=True))
    op.create_index(op.f('ix_users_delete_after'), 'users', ['delete_after'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_users_delete_after'), table_name='users')
    op.drop_column('users', 'delete_after')
    op.drop_column('users', 'deactivated_at')
