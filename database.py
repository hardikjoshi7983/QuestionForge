from datetime import datetime
import os
from urllib.parse import urlsplit, urlunsplit
import certifi
from sqlalchemy import DateTime, Integer, String, Text, create_engine
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import NullPool

DATABASE_URL = os.getenv("DATABASE_URL")

# Fail fast on Vercel if the URL is missing; use local fallback for development
if not DATABASE_URL:
    if os.getenv("VERCEL"):
        raise RuntimeError("DATABASE_URL is not set in Vercel Environment Variables.")
    DATABASE_URL = "mysql+pymysql://root:123456@localhost:3306/question_paper_generator"

# Ensure the driver is PyMySQL
if DATABASE_URL.startswith("mysql://"):
    DATABASE_URL = DATABASE_URL.replace("mysql://", "mysql+pymysql://", 1)

parts = urlsplit(DATABASE_URL)
hostname = (parts.hostname or "").lower()

# Strip any CA/SSL query parameters from the URL; we will pass SSL via connect_args
if "tidbcloud.com" in hostname and parts.query:
    DATABASE_URL = urlunsplit((parts.scheme, parts.netloc, parts.path, "", parts.fragment))

is_local = hostname in {"localhost", "127.0.0.1", "::1"} or DATABASE_URL.startswith("sqlite")

if is_local:
    # Local development settings
    engine = create_engine(DATABASE_URL, poolclass=NullPool)
else:
    # Production settings for TiDB Cloud
    engine = create_engine(
        DATABASE_URL,
        poolclass=NullPool,          # Best for serverless to avoid holding idle connections
        pool_recycle=300,            # Recycle connections before TiDB's 5-minute idle timeout
        connect_args={
            "ssl": {"ca": certifi.where()},  # Use certifi's CA bundle for TLS[reference:6]
            "ssl_verify_cert": True,
            "ssl_verify_identity": True,
        },
    )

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