from datetime import datetime
import os
from urllib.parse import urlsplit, urlunsplit

import certifi
from sqlalchemy import DateTime, Integer, String, Text, create_engine
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import NullPool

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    if os.getenv("VERCEL"):
        raise RuntimeError("DATABASE_URL is not set in Vercel Environment Variables.")
    DATABASE_URL = "mysql+pymysql://root:123456@localhost:3306/question_paper_generator"

# Ensure SQLAlchemy uses the PyMySQL driver
if DATABASE_URL.startswith("mysql://"):
    DATABASE_URL = DATABASE_URL.replace("mysql://", "mysql+pymysql://", 1)

parts = urlsplit(DATABASE_URL)
hostname = (parts.hostname or "").lower()

# Strip TiDB Cloud CA query params; SSL is passed via connect_args below
if "tidbcloud.com" in hostname and parts.query:
    DATABASE_URL = urlunsplit(
        (parts.scheme, parts.netloc, parts.path, "", parts.fragment)
    )

is_local = hostname in {"localhost", "127.0.0.1", "::1"} or DATABASE_URL.startswith("sqlite")

if is_local:
    engine = create_engine(DATABASE_URL, poolclass=NullPool)
else:
    engine = create_engine(
        DATABASE_URL,
        poolclass=NullPool,
        pool_recycle=300,
        connect_args={
            "ssl": {"ca": certifi.where()},
            "ssl_verify_cert": True,
            "ssl_verify_identity": True,
        },
    )

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(180), nullable=False)
    source_files: Mapped[str] = mapped_column(Text, nullable=False)
    extra_context: Mapped[str | None] = mapped_column(Text, nullable=True)
    question_data: Mapped[str] = mapped_column(LONGTEXT, nullable=False)
    total_questions: Mapped[int] = mapped_column(Integer, nullable=False)
    total_marks: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)