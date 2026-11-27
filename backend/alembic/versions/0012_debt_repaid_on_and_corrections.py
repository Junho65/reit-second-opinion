"""debt repaid_on and corrections

Revision ID: 0012
Revises: 0011
Create Date: 2026-11-26 23:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '0012'
down_revision: Union[str, Sequence[str], None] = '0011'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 공시 기준일 뒤에 상환된 차입(지금 남은 차입에서 뺀다)과, 공시 원문을 다시 읽어 고친 내용의 근거. 값은 app.debt_corrections가 채운다
    op.add_column('debt', sa.Column('repaid_on', sa.Date(), nullable=True))
    op.add_column('debt', sa.Column('corrections', postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('debt', 'corrections')
    op.drop_column('debt', 'repaid_on')
