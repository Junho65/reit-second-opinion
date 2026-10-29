import os

from sqlalchemy import MetaData, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase

# docker-compose.yml의 기본값과 같다. 다른 값을 쓰면 DATABASE_URL로 덮어쓴다.
DEFAULT_DATABASE_URL = "postgresql+psycopg://reit:reit_dev_password@localhost:5432/reit"

# 제약 이름을 규칙으로 고정해 마이그레이션에서 이름이 흔들리지 않게 한다.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def get_database_url() -> str:
    return os.environ.get("DATABASE_URL") or DEFAULT_DATABASE_URL


def make_engine(url: str | None = None) -> Engine:
    return create_engine(url or get_database_url())
