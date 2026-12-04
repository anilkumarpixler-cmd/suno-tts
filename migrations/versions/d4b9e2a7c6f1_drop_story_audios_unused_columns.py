"""drop story_audios.chunks, chunks_done, device_id

Revision ID: d4b9e2a7c6f1
Revises: c8a1f4e6b2d3
Create Date: 2026-12-03

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = 'd4b9e2a7c6f1'
down_revision: Union[str, Sequence[str], None] = 'c8a1f4e6b2d3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # Never read: a replay finds the made chunks on disk (or in partial_samples), and device_id
    # only held the last phone that played the story.
    op.drop_index('ix_story_audios_device', table_name='story_audios')
    op.drop_column('story_audios', 'device_id')
    op.drop_column('story_audios', 'chunks')
    op.drop_column('story_audios', 'chunks_done')


def downgrade() -> None:
    """Downgrade schema."""
    # The columns come back empty: the dropped values are not restored.
    op.add_column(
        'story_audios',
        sa.Column('chunks_done', sa.SmallInteger(), server_default='0', nullable=False),
    )
    op.add_column('story_audios', sa.Column('chunks', postgresql.JSONB(), nullable=True))
    op.add_column(
        'story_audios',
        sa.Column('device_id', sa.String(length=64), server_default='', nullable=False),
    )
    op.create_index(
        'ix_story_audios_device', 'story_audios', ['device_id', sa.literal_column('created_at DESC')]
    )
