from datetime import datetime
from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
import os
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

# Read the connection string from Vercel's environment variables
DATABASE_URL = os.getenv("mysql+pymysql://root:123456@localhost:3306/question_paper_generator")

# Use NullPool to prevent connection leaks in serverless environments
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
