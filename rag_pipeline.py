import json
import logging
import math
import os
import re
import time
from collections import Counter
from typing import Any

import groq
from dotenv import load_dotenv
from json_repair import repair_json
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
logger = logging.getLogger(__name__)

MARKS_LIST = (1, 2, 3, 4, 5, 10)
MAX_BATCH_ATTEMPTS = 100000
OUTPUT_TOKEN_LIMIT = int(os.getenv("GROQ_MAX_OUTPUT_TOKENS", "15000"))
MAX_CONTEXT_CHARS = int(os.getenv("GROQ_MAX_CONTEXT_CHARS", "9000"))


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True when Groq rejected the request due to quota/rate limits (HTTP 429)."""
    if isinstance(exc, groq.RateLimitError):
        return True
    text = str(exc).lower()
    return "429" in text or "rate_limit" in text or "rate limit" in text


def _response_to_text(content: Any) -> str:
    """Convert the common LangChain/Groq response shapes into plain text."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part).strip()

    return "" if content is None else str(content).strip()


def _extract_json(text: str) -> dict:
    """Parse a JSON object, tolerating code fences and minor JSON mistakes."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Groq returned an empty response.")

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Groq did not return a JSON object.")

    json_text = cleaned[start:end + 1]
    try:
        value = json.loads(json_text)
    except json.JSONDecodeError as original_error:
        try:
            value = repair_json(json_text, return_objects=True)
        except Exception as repair_error:
            raise ValueError("Groq returned incomplete or invalid JSON.") from repair_error
        if not isinstance(value, dict):
            raise ValueError("Groq returned invalid JSON data.") from original_error

    if not isinstance(value, dict):
        raise ValueError("Groq returned an unexpected JSON structure.")
    return value


def _clean_counts(counts: dict) -> dict[str, int]:
    clean = {}
    for mark in MARKS_LIST:
        value = counts.get(str(mark), counts.get(mark, 0))
        try:
            value = int(value or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid question count for {mark}-mark questions.") from exc
        if value < 0:
            raise ValueError("Question counts cannot be negative.")
        if value > 30:
            raise ValueError("Maximum 30 questions are allowed per marks category.")
        clean[str(mark)] = value

    if sum(clean.values()) == 0:
        raise ValueError("Please select at least one question.")
    return clean


def _make_llm(api_key: str, model_name: str) -> ChatGroq:
    """Configure a JSON producing Groq chat model with bounded retries."""
    model_kwargs = {"response_format": {"type": "json_object"}}

    if model_name.startswith("openai/gpt-oss"):
        model_kwargs["reasoning_effort"] = "low"
        model_kwargs["reasoning_format"] = "hidden"

    return ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=0.2,
        max_tokens=OUTPUT_TOKEN_LIMIT,
        timeout=100000,
        max_retries=2,
        model_kwargs=model_kwargs,
    )


def _extract_batch_questions(result: dict, mark: int) -> list[dict]:
    sections = result.get("sections")
    if not isinstance(sections, list):
        raise ValueError("Groq response is missing its sections list.")

    for section in sections:
        if not isinstance(section, dict):
            continue
        try:
            section_mark = int(section.get("marks"))
        except (TypeError, ValueError):
            continue
        if section_mark == mark:
            questions = section.get("questions")
            if not isinstance(questions, list):
                raise ValueError(f"Groq returned an invalid {mark}-mark question list.")
            return questions

    raise ValueError(f"Groq did not return the {mark}-mark section.")


def _validate_question(question: Any, mark: int) -> dict:
    if not isinstance(question, dict):
        raise ValueError(f"Groq returned an invalid {mark}-mark question.")

    question_text = question.get("question")
    if not isinstance(question_text, str) or not question_text.strip():
        raise ValueError(f"Groq returned an empty {mark}-mark question.")

    options = question.get("options", [])
    if options is None:
        options = []
    if not isinstance(options, list):
        raise ValueError(f"Groq returned invalid answer choices for a {mark}-mark question.")

    return {
        "question": question_text.strip(),
        "options": [str(option).strip() for option in options if str(option).strip()],
        "answer": str(question.get("answer") or "Answer not provided.").strip(),
        "explanation": str(question.get("explanation") or "").strip(),
        "source": str(question.get("source") or "Uploaded PDF").strip(),
    }


def _batch_size(mark: int) -> int:
    return 3 if mark >= 5 else 6


def _generate_batch(
    llm: ChatGroq,
    prompt: ChatPromptTemplate,
    *,
    mark: int,
    batch_count: int,
    counts: dict[str, int],
    context: str,
    extra_context: str,
    prior_questions: list[dict],
) -> list[dict]:
    previous = [item["question"] for item in prior_questions]
    last_error = None

    for attempt in range(1, MAX_BATCH_ATTEMPTS + 1):
        messages = prompt.format_messages(
            counts=json.dumps(counts),
            mark=mark,
            batch_count=batch_count,
            extra_context=extra_context or "No additional instructions.",
            context=context,
            prior_questions=json.dumps(previous, ensure_ascii=False),
            retry_note=(
                "This is a retry. Return a complete JSON object and exactly the requested number of questions."
                if attempt > 1 else ""
            ),
        )
        try:
            response = llm.invoke(messages)
            response_text = _response_to_text(getattr(response, "content", None))
            if not response_text:
                metadata = getattr(response, "response_metadata", {}) or {}
                logger.warning(
                    "Groq returned empty content for %s-mark batch; finish_reason=%s, attempt=%s",
                    mark, metadata.get("finish_reason"), attempt,
                )
                raise ValueError("Groq returned an empty response.")

            parsed = _extract_json(response_text)
            questions = _extract_batch_questions(parsed, mark)
            if len(questions) < batch_count:
                raise ValueError(
                    f"Groq returned {len(questions)} of {batch_count} requested questions."
                )

            return [_validate_question(item, mark) for item in questions[:batch_count]]

        except Exception as exc:
            last_error = exc
            logger.warning(
                "Question batch failed (mark=%s, attempt=%s/%s): %s",
                mark, attempt, MAX_BATCH_ATTEMPTS, exc,
            )

            # Do NOT retry or split when the daily/rate quota is exhausted.
            if _is_rate_limit_error(exc):
                raise RuntimeError(
                    "Groq API rate limit reached (daily token quota exhausted). "
                    "Wait for the quota to reset, switch GROQ_MODEL in Vercel "
                    "(e.g. llama-3.1-8b-instant), or request fewer questions."
                ) from exc

            if attempt < MAX_BATCH_ATTEMPTS:
                time.sleep(min(attempt, 2))

    raise RuntimeError(
        f"Groq could not complete {batch_count} question(s) for the {mark}-mark "
        f"category after {MAX_BATCH_ATTEMPTS} attempts. Try again, reduce the number "
        "of questions, or check your Groq model and API limits."
    ) from last_error


def _generate_resilient_batch(
    llm: ChatGroq,
    prompt: ChatPromptTemplate,
    *,
    mark: int,
    batch_count: int,
    counts: dict[str, int],
    context: str,
    extra_context: str,
    prior_questions: list[dict],
) -> list[dict]:
    try:
        return _generate_batch(
            llm, prompt, mark=mark, batch_count=batch_count, counts=counts,
            context=context, extra_context=extra_context,
            prior_questions=prior_questions,
        )
    except RuntimeError as exc:
        # Never split batches on rate-limit errors; splitting only wastes more requests.
        if _is_rate_limit_error(exc) or "rate limit" in str(exc).lower() or batch_count <= 1:
            raise

        first_count = batch_count // 2
        second_count = batch_count - first_count
        logger.warning(
            "Splitting failed %s-mark batch of %s into %s and %s questions",
            mark, batch_count, first_count, second_count,
        )

        first_half = _generate_resilient_batch(
            llm, prompt, mark=mark, batch_count=first_count, counts=counts,
            context=context, extra_context=extra_context,
            prior_questions=prior_questions,
        )
        second_half = _generate_resilient_batch(
            llm, prompt, mark=mark, batch_count=second_count, counts=counts,
            context=context, extra_context=extra_context,
            prior_questions=prior_questions + first_half,
        )
        return first_half + second_half


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]{2,}", (text or "").lower())


def _tfidf_retrieve(chunks: list[Document], query: str, k: int) -> list[Document]:
    """Pure-Python TF-IDF fallback retriever for Vercel serverless environments."""
    if not chunks:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return chunks[:k]

    chunk_tokens_list = [_tokenize(doc.page_content) for doc in chunks]
    n_docs = len(chunks)

    df = Counter()
    for tokens in chunk_tokens_list:
        for term in set(tokens):
            df[term] += 1

    def idf(term: str) -> float:
        return math.log((1 + n_docs) / (1 + df.get(term, 0))) + 1.0

    query_counts = Counter(query_tokens)
    query_vec = {
        term: (1 + math.log(cnt)) * idf(term)
        for term, cnt in query_counts.items()
    }
    query_norm = math.sqrt(sum(v * v for v in query_vec.values())) or 1.0

    scored = []
    for idx, (doc, tokens) in enumerate(zip(chunks, chunk_tokens_list)):
        if not tokens:
            continue
        doc_counts = Counter(tokens)
        dot = 0.0
        for term, q_val in query_vec.items():
            cnt = doc_counts.get(term)
            if cnt:
                d_val = (1 + math.log(cnt)) * idf(term)
                dot += q_val * d_val
        doc_norm = math.sqrt(
            sum(
                ((1 + math.log(cnt)) * idf(term)) ** 2
                for term, cnt in doc_counts.items()
            )
        ) or 1.0
        score = dot / (query_norm * doc_norm)
        scored.append((score, idx, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, _, doc in scored[:k]] or chunks[:k]


def generate_question_paper(pdf_texts, counts, extra_context=""):
    """Create and validate all requested questions in small recoverable batches."""
    clean_counts = _clean_counts(counts)
    requested = sum(clean_counts.values())

    documents = []
    for item in pdf_texts or []:
        text = str(item.get("text") or "").strip()
        if text:
            documents.append(Document(
                page_content=text,
                metadata={"source": item.get("name", "Uploaded PDF")},
            ))

    if not documents:
        raise ValueError("No readable text was found in the uploaded PDFs.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("Could not create document chunks from the PDFs.")

    query = (
        "Find important syllabus concepts, definitions, processes, comparisons, "
        "examples, and facts suitable for examination questions. "
        + (extra_context or "")
    )

    retrieved_docs = []
    # FastEmbed is skipped by default on Vercel (fastembed 0.10 incompatibility +
    # model download latency on cold starts). Set USE_FASTEMBED=1 to enable.
    use_fastembed = os.getenv("USE_FASTEMBED", "0").strip().lower() in {"1", "true", "yes"}

    if use_fastembed:
        try:
            cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or "/tmp/fastembed_cache"
            cache_dir = cache_dir.strip() or "/tmp/fastembed_cache"
            os.makedirs(cache_dir, exist_ok=True)

            embeddings = FastEmbedEmbeddings(
                model_name=os.getenv(
                    "EMBEDDING_MODEL",
                    "BAAI/bge-small-en-v1.5",
                ),
                cache_dir=cache_dir,
                threads=1,
            )
            vector_store = FAISS.from_documents(chunks, embeddings)
            retrieved_docs = vector_store.similarity_search(
                query, k=min(16, len(chunks))
            )
        except Exception as exc:
            logger.exception(
                "FastEmbed/FAISS failed, falling back to TF-IDF retrieval: %s", exc
            )

    if not retrieved_docs:
        # Instant pure-Python TF-IDF retrieval (no model download, no native libs)
        retrieved_docs = _tfidf_retrieve(chunks, query, k=min(16, len(chunks)))

    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'PDF')}]\n{doc.page_content}"
        for doc in retrieved_docs
    ).strip()

    if not context:
        raise ValueError("No relevant reference material was retrieved from the PDFs.")
    context = context[:MAX_CONTEXT_CHARS]

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add your Groq API key to the .env file.")

    model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
    llm = _make_llm(api_key, model_name)

    system_prompt = """
You are an expert examination question setter. Use only the supplied reference material.
Return one valid JSON object and no markdown or text outside the JSON.
The object must have this shape:
{"sections":[{"marks":1,"questions":[{"question":"...","options":[],"answer":"...","explanation":"...","source":"..."}]}]}
Every question must be supported by the provided PDF context. Avoid duplicates. Give a correct model answer, a useful short explanation, and the source filename or topic. For multiple-choice questions, provide exactly four options; otherwise use an empty options array. Match answer depth to the marks. Do not invent details if the source is unclear.
""".strip()

    human_prompt = """
Requested counts by marks: {counts}

Generate exactly {batch_count} NEW questions for the {mark}-mark category in this batch.
Return one section for this mark only, with exactly {batch_count} questions.

Additional user instructions:
{extra_context}

Questions already generated for this marks category (do not repeat or closely rephrase):
{prior_questions}

Reference material:
{context}

{retry_note}
Return JSON only, with the required sections/questions structure.
""".strip()

    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=system_prompt),
        ("human", human_prompt),
    ])

    all_sections = []
    for mark in MARKS_LIST:
        wanted = clean_counts[str(mark)]
        if wanted == 0:
            continue

        generated = []
        batch_size = _batch_size(mark)
        while len(generated) < wanted:
            current_batch = min(batch_size, wanted - len(generated))
            new_questions = _generate_resilient_batch(
                llm,
                prompt,
                mark=mark,
                batch_count=current_batch,
                counts=clean_counts,
                context=context,
                extra_context=extra_context,
                prior_questions=generated,
            )
            generated.extend(new_questions)

        if len(generated) != wanted:
            raise RuntimeError(f"Could not complete the requested {mark}-mark question section.")
        all_sections.append({"marks": mark, "questions": generated})

    actual = sum(len(section["questions"]) for section in all_sections)
    if actual != requested:
        raise RuntimeError(
            f"Generated {actual} of {requested} requested questions. Please try again."
        )

    return {"sections": all_sections}
