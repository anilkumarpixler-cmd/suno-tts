"""index stories.created_at (GET /api/stories sorts by it)

Revision ID: f7c2a9d4e1b8
Revises: d4b9e2a7c6f1
Create Date: 2026-12-03 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'f7c2a9d4e1b8'
down_revision: Union[str, Sequence[str], None] = 'd4b9e2a7c6f1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_index(op.f('ix_stories_created_at'), 'stories', ['created_at'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_stories_created_at'), table_name='stories')
