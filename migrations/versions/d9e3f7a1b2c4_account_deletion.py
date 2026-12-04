"""account deletion (users.delete_after, pending_deletion status, account_deletion_feedback)

Revision ID: d9e3f7a1b2c4
Revises: c4d8e2f6a913
Create Date: 2026-12-01 15:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd9e3f7a1b2c4'
down_revision: Union[str, Sequence[str], None] = 'c4d8e2f6a913'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('users', sa.Column('delete_after', sa.DateTime(timezone=True), nullable=True))
    op.drop_constraint('ck_users_status', 'users', type_='check')
    op.create_check_constraint(
        'ck_users_status', 'users', "status IN ('active', 'deactivated', 'pending_deletion')"
    )
    op.create_table(
        'account_deletion_feedback',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=True),
        sa.Column('reason', sa.String(length=100), nullable=False),
        sa.Column('other_text', sa.String(length=200), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(
        'ix_account_deletion_feedback_user_id', 'account_deletion_feedback', ['user_id']
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('ix_account_deletion_feedback_user_id', table_name='account_deletion_feedback')
    op.drop_table('account_deletion_feedback')
    # Accounts waiting to be deleted go back to active: the old rule has no such status.
    op.execute("UPDATE users SET status = 'active' WHERE status = 'pending_deletion'")
    op.drop_constraint('ck_users_status', 'users', type_='check')
    op.create_check_constraint('ck_users_status', 'users', "status IN ('active', 'deactivated')")
    op.drop_column('users', 'delete_after')
