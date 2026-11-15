"""fx rate table and overseas benchmark names

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-15 10:12:41.508127

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '0010'
down_revision: Union[str, Sequence[str], None] = '0009'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('fx_rate',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('currency', sa.String(length=3), nullable=False),
    sa.Column('as_of', sa.Date(), nullable=False),
    sa.Column('krw_per_unit', sa.Numeric(precision=14, scale=4), nullable=False),
    sa.Column('source', sa.String(length=40), nullable=False),
    sa.Column('fetched_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_fx_rate')),
    sa.UniqueConstraint('currency', 'as_of', name=op.f('uq_fx_rate_currency'))
    )
    # 공시 추출은 SOFR를 아직 몰라 OTHER로 적었다(이제 SOFR를 기준금리로 쓴다). 원문에 SOFR라고 적힌 미국 달러 차입만 이름을 고친다.
    op.execute(
        "UPDATE debt SET benchmark_index = 'SOFR' "
        "WHERE benchmark_index = 'OTHER' AND original_currency = 'USD' AND rate_type_raw ILIKE '%SOFR%'"
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("UPDATE debt SET benchmark_index = 'OTHER' WHERE benchmark_index = 'SOFR' AND extraction_id IS NOT NULL")
    op.drop_table('fx_rate')
