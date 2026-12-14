from datetime import datetime
import os
from sqlalchemy import DateTime, Integer, String, Text, create_engine
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import NullPool

# Correct usage: first argument is the env variable NAME, second is local fallback
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "mysql+pymysql://root:123456@localhost:3306/question_paper_generator"
)

if not DATABASE_URL:
    raise ValueError("DATABASE_URL environment variable is not set")

# Ensure mysql:// becomes mysql+pymysql:// for SQLAlchemy + PyMySQL
if DATABASE_URL.startswith("mysql://"):
    DATABASE_URL = DATABASE_URL.replace("mysql://", "mysql+pymysql://", 1)

engine = create_engine(DATABASE_URL, poolclass=NullPool)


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