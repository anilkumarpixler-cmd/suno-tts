"""drop login_activity.device_type

Revision ID: c8a1f4e6b2d3
Revises: b3f9d2e7c1a4
Create Date: 2026-12-03

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'c8a1f4e6b2d3'
down_revision: Union[str, Sequence[str], None] = 'b3f9d2e7c1a4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # Never shown anywhere: device_name and platform already describe the device.
    op.drop_column('login_activity', 'device_type')


def downgrade() -> None:
    """Downgrade schema."""
    # The column comes back empty: the dropped values are not restored.
    op.add_column('login_activity', sa.Column('device_type', sa.String(length=20), nullable=True))
