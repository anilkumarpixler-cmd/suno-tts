"""Help & Support messages (support_requests)

Revision ID: e5f1a8c3d7b9
Revises: d9e3f7a1b2c4
Create Date: 2026-12-01 18:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'e5f1a8c3d7b9'
down_revision: Union[str, Sequence[str], None] = 'd9e3f7a1b2c4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'support_requests',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=True),
        sa.Column('type', sa.String(length=20), nullable=False),
        sa.Column('fields', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('rating', sa.SmallInteger(), nullable=True),
        sa.Column('app_version', sa.String(length=20), nullable=True),
        sa.Column('platform', sa.String(length=20), nullable=True),
        sa.Column('os_version', sa.String(length=20), nullable=True),
        sa.Column('theme', sa.String(length=10), nullable=True),
        sa.Column('status', sa.String(length=20), server_default='new', nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
        sa.CheckConstraint(
            "type IN ('problem', 'contact', 'feedback', 'rating', 'feature', 'story_request')",
            name='ck_support_requests_type',
        ),
        sa.CheckConstraint(
            "status IN ('new', 'in_progress', 'closed')", name='ck_support_requests_status'
        ),
        sa.CheckConstraint(
            'rating IS NULL OR rating BETWEEN 1 AND 5', name='ck_support_requests_rating'
        ),
    )
    op.create_index('ix_support_requests_user_id', 'support_requests', ['user_id'])
    op.create_index('ix_support_requests_type', 'support_requests', ['type'])
    op.create_index('ix_support_requests_status', 'support_requests', ['status'])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('ix_support_requests_status', table_name='support_requests')
    op.drop_index('ix_support_requests_type', table_name='support_requests')
    op.drop_index('ix_support_requests_user_id', table_name='support_requests')
    op.drop_table('support_requests')
