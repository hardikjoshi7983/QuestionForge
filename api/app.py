import io
import json
import logging
import os
from datetime import datetime
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pymupdf import open as open_pdf
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.concurrency import run_in_threadpool

from database import Base, Paper
from database import Base, Paper, SessionLocal, engine
from rag_pipeline import generate_question_paper

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "mysql+pymysql://root:123456@localhost:3306/question_paper_generator",
)



app = FastAPI(
    title="AI Question Paper Generator",
    description="RAG-powered question paper generation from multiple PDF documents.",
    version="1.0.0",
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="AI Question Paper Generator",
    description="RAG-powered question paper generation from multiple PDF documents.",
    version="1.0.0",
)

@app.middleware("http")
async def normalize_vercel_path(request: Request, call_next):
    path = request.scope.get("path", "")
    for prefix in ("/api/app", "/api/index"):
        if path == prefix:
            request.scope["path"] = "/"
            break
        if path.startswith(prefix + "/"):
            request.scope["path"] = path[len(prefix):]
            break
    return await call_next(request)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.on_event("startup")
def create_database_tables():
    Base.metadata.create_all(bind=engine)


def extract_pdf_text(file_bytes: bytes) -> str:
    doc = open_pdf(stream=file_bytes, filetype="pdf")
    try:
        return "\n".join(page.get_text("text") for page in doc).strip()
    finally:
        doc.close()


def configure_error(message: str) -> RedirectResponse:
    return RedirectResponse(
        "/configure?error=" + quote(message),
        status_code=303,
    )


@app.get("/", response_class=HTMLResponse, name="home")
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/configure", response_class=HTMLResponse, name="configure")
def configure_page(request: Request, error: str | None = None):
    return templates.TemplateResponse(
        "configure.html",
        {"request": request, "error": error},
    )


@app.post("/configure", name="generate_paper")
async def generate_paper(
    request: Request,
    pdf_files: list[UploadFile] = File(...),
    paper_title: str = Form(""),
    extra_context: str = Form(""),
    count_1: int = Form(0),
    count_2: int = Form(0),
    count_3: int = Form(0),
    count_4: int = Form(0),
    count_5: int = Form(0),
    count_10: int = Form(0),
):
    counts = {
        "1": count_1, "2": count_2, "3": count_3,
        "4": count_4, "5": count_5, "10": count_10,
    }

    if any(value < 0 or value > 30 for value in counts.values()):
        return configure_error("Each question count must be between 0 and 30.")
    if sum(counts.values()) == 0:
        return configure_error("Choose at least one question.")

    pdf_texts = []
    filenames = []
    total_bytes = 0

    for uploaded in pdf_files:
        if not uploaded.filename:
            continue
        if not uploaded.filename.lower().endswith(".pdf"):
            return configure_error("Only PDF files are supported.")

        file_bytes = await uploaded.read()
        total_bytes += len(file_bytes)
        if total_bytes > 40 * 1024 * 1024:
            return configure_error("Combined PDF size must be 40 MB or less.")

        try:
            extracted = extract_pdf_text(file_bytes)
        except Exception:
            logger.exception("Could not read uploaded PDF: %s", uploaded.filename)
            return configure_error(
                f"Could not read {uploaded.filename}. Check that it is a valid PDF."
            )

        if extracted:
            safe_name = uploaded.filename.replace("/", "_").replace("\\", "_")
            pdf_texts.append({"name": safe_name, "text": extracted})
            filenames.append(safe_name)

    if not pdf_texts:
        return configure_error("Upload at least one readable, text-based PDF.")

    try:
        # Embedding and Groq calls are synchronous. Run them off the async event loop
        # so other page requests can still be served while a paper is generated.
        result = await run_in_threadpool(
            generate_question_paper,
            pdf_texts,
            counts,
            extra_context,
        )
        total_marks = sum(int(mark) * count for mark, count in counts.items())
        requested_questions = sum(counts.values())
        generated_questions = sum(
            len(section.get("questions", []))
            for section in result.get("sections", [])
        )
        if generated_questions != requested_questions:
            raise RuntimeError(
                f"Only {generated_questions} of {requested_questions} questions were generated."
            )

        with SessionLocal() as session:
            paper = Paper(
                title=paper_title.strip() or "Generated Question Paper",
                source_files=", ".join(filenames),
                extra_context=extra_context,
                question_data=json.dumps(result, ensure_ascii=False),
                total_questions=generated_questions,
                total_marks=total_marks,
                created_at=datetime.utcnow(),
            )
            session.add(paper)
            session.commit()
            session.refresh(paper)
            paper_id = paper.id

        return RedirectResponse(url=f"/result/{paper_id}", status_code=303)

    except Exception as exc:
        logger.exception("Question paper generation failed")
        message = str(exc).strip() or "An unexpected error occurred."
        return configure_error(f"Generation failed: {message[:260]}")


@app.get("/result/{paper_id}", response_class=HTMLResponse, name="result")
def result_page(request: Request, paper_id: int):
    with SessionLocal() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            return HTMLResponse("Question paper not found.", status_code=404)
        paper_data = {
            "id": paper.id,
            "title": paper.title,
            "source_files": paper.source_files,
            "total_questions": paper.total_questions,
            "total_marks": paper.total_marks,
        }
        questions = json.loads(paper.question_data)

    return templates.TemplateResponse(
        "result.html",
        {"request": request, "paper": paper_data, "questions": questions},
    )


@app.get("/download/{paper_id}/{kind}", name="download")
def download_paper(paper_id: int, kind: str):
    if kind not in {"questions", "answers"}:
        return HTMLResponse("Invalid download type.", status_code=400)

    with SessionLocal() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            return HTMLResponse("Question paper not found.", status_code=404)
        paper_title = paper.title
        source_files = paper.source_files
        total_questions = paper.total_questions
        total_marks = paper.total_marks
        questions = json.loads(paper.question_data)

    lines = [
        paper_title.upper(), "=" * 64,
        f"Total questions: {total_questions}",
        f"Maximum marks: {total_marks}",
        f"Source files: {source_files}", "",
    ]

    for section in questions.get("sections", []):
        lines.extend([
            f"\nSECTION: {section.get('marks')} MARK QUESTION(S)",
            "-" * 50,
        ])
        for index, question in enumerate(section.get("questions", []), 1):
            lines.append(f"{index}. {question.get('question', '')}")
            for option in question.get("options", []) or []:
                lines.append(f"   {option}")
            if kind == "answers":
                lines.append(f"   Answer: {question.get('answer', 'Not provided')}")
                if question.get("explanation"):
                    lines.append(f"   Explanation: {question['explanation']}")
            lines.append("")

    content = "\n".join(lines).encode("utf-8")
    suffix = "with_answers" if kind == "answers" else "questions_only"
    filename = f"question_paper_{paper_id}_{suffix}.txt"

    return StreamingResponse(
        io.BytesIO(content),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
from sqlalchemy.orm import sessionmaker

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)