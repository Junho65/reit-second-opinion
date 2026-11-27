"""appraisal detail on asset and appraisal percentile in valuation cache

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-26 19:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '0011'
down_revision: Union[str, Sequence[str], None] = '0010'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 감정가의 근거(기관별 값, 기준일, 실린 문서). 값은 app.appraisals가 채운다
    op.add_column('asset', sa.Column('appraisal_detail', postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    # 감정가가 추정 분포에서 상위 몇 %인지. 편입가의 위치(purchase_percentile)와 같은 계산이다
    op.add_column('valuation_cache', sa.Column('appraisal_percentile', sa.Numeric(precision=5, scale=2), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('valuation_cache', 'appraisal_percentile')
    op.drop_column('asset', 'appraisal_detail')
