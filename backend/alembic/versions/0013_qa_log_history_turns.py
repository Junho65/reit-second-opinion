"""qa_log history_turns

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-12 21:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '0013'
down_revision: Union[str, Sequence[str], None] = '0012'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 근거 Q&A가 함께 보낸 앞선 대화 수(단기 메모리). 이전 기록은 모두 한 번짜리 질문이었으므로 기본값 0이 맞다
    op.add_column('qa_log', sa.Column('history_turns', sa.SmallInteger(), server_default=sa.text('0'), nullable=False))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('qa_log', 'history_turns')
