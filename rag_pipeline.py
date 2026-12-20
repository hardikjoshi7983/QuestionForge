
import json
import logging
import math
import os
import re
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

OUTPUT_TOKEN_LIMIT = int(
    os.getenv("GROQ_MAX_OUTPUT_TOKENS", "15000")
)

MAX_CONTEXT_CHARS = int(
    os.getenv("GROQ_MAX_CONTEXT_CHARS", "6000")
)


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

def _is_rate_limit_error(exc: BaseException) -> bool:
    if isinstance(exc, groq.RateLimitError):
        return True

    error_text = str(exc).lower()

    return (
        "429" in error_text
        or "rate_limit" in error_text
        or "rate limit" in error_text
    )


# --------------------------------------------------
# RESPONSE HANDLING
# --------------------------------------------------

def _response_to_text(content: Any) -> str:

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))

        return "\n".join(parts).strip()

    return "" if content is None else str(content).strip()


def _extract_json(text: str) -> dict:

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Groq returned an empty response.")

    cleaned = text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start < 0 or end < start:
        raise ValueError("Groq did not return a JSON object.")

    json_text = cleaned[start:end + 1]

    try:
        value = json.loads(json_text)

    except json.JSONDecodeError:

        try:
            value = repair_json(
                json_text,
                return_objects=True
            )

        except Exception as exc:
            raise ValueError(
                "Groq returned incomplete or invalid JSON."
            ) from exc

    if not isinstance(value, dict):
        raise ValueError("Invalid JSON response structure.")

    return value


# --------------------------------------------------
# QUESTION COUNT VALIDATION
# --------------------------------------------------

def _clean_counts(counts: dict) -> dict[str, int]:

    clean = {}

    for mark in MARKS_LIST:

        value = counts.get(
            str(mark),
            counts.get(mark, 0)
        )

        try:
            value = int(value or 0)

        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid question count for {mark}-mark questions."
            ) from exc

        if value < 0:
            raise ValueError(
                "Question counts cannot be negative."
            )

        if value > 30:
            raise ValueError(
                "Maximum 30 questions allowed per marks category."
            )

        clean[str(mark)] = value

    if sum(clean.values()) == 0:
        raise ValueError(
            "Please select at least one question."
        )

    return clean


# --------------------------------------------------
# GROQ MODEL
# --------------------------------------------------

def _make_llm(api_key: str, model_name: str) -> ChatGroq:

    model_kwargs = {
        "response_format": {
            "type": "json_object"
        }
    }

    if model_name.startswith("openai/gpt-oss-120b"):

        model_kwargs["reasoning_effort"] = "low"
        model_kwargs["reasoning_format"] = "hidden"

    return ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=0.2,
        max_tokens=OUTPUT_TOKEN_LIMIT,
        timeout=45,
        max_retries=1,
        model_kwargs=model_kwargs
    )


# --------------------------------------------------
# QUESTION VALIDATION
# --------------------------------------------------

def _validate_question(question: Any, mark: int) -> dict:

    if not isinstance(question, dict):
        raise ValueError(
            f"Invalid {mark}-mark question."
        )

    question_text = question.get("question")

    if not isinstance(question_text, str) or not question_text.strip():
        raise ValueError(
            f"Empty {mark}-mark question received."
        )

    options = question.get("options", [])

    if options is None:
        options = []

    if not isinstance(options, list):
        raise ValueError(
            f"Invalid options for {mark}-mark question."
        )

    return {
        "question": question_text.strip(),

        "options": [
            str(option).strip()
            for option in options
            if str(option).strip()
        ],

        "answer": str(
            question.get("answer") or "Answer not provided."
        ).strip(),

        "explanation": str(
            question.get("explanation") or ""
        ).strip(),

        "source": str(
            question.get("source") or "Uploaded PDF"
        ).strip()
    }


# --------------------------------------------------
# TF-IDF RETRIEVAL
# --------------------------------------------------

def _tokenize(text: str) -> list[str]:

    return re.findall(
        r"[a-zA-Z0-9]{2,}",
        (text or "").lower()
    )


def _tfidf_retrieve(
    chunks: list[Document],
    query: str,
    k: int
) -> list[Document]:

    if not chunks:
        return []

    query_tokens = _tokenize(query)

    if not query_tokens:
        return chunks[:k]

    chunk_tokens_list = [
        _tokenize(doc.page_content)
        for doc in chunks
    ]

    n_docs = len(chunks)

    df = Counter()

    for tokens in chunk_tokens_list:

        for term in set(tokens):
            df[term] += 1

    def idf(term: str) -> float:

        return (
            math.log(
                (1 + n_docs) / (1 + df.get(term, 0))
            ) + 1.0
        )

    query_counts = Counter(query_tokens)

    query_vec = {
        term: (1 + math.log(cnt)) * idf(term)
        for term, cnt in query_counts.items()
    }

    query_norm = math.sqrt(
        sum(v * v for v in query_vec.values())
    ) or 1.0

    scored = []

    for idx, (doc, tokens) in enumerate(
        zip(chunks, chunk_tokens_list)
    ):

        if not tokens:
            continue

        doc_counts = Counter(tokens)

        dot = 0.0

        for term, q_val in query_vec.items():

            cnt = doc_counts.get(term)

            if cnt:
                d_val = (
                    (1 + math.log(cnt)) * idf(term)
                )

                dot += q_val * d_val

        doc_norm = math.sqrt(
            sum(
                (
                    (1 + math.log(cnt)) * idf(term)
                ) ** 2
                for term, cnt in doc_counts.items()
            )
        ) or 1.0

        score = dot / (query_norm * doc_norm)

        scored.append((score, idx, doc))

    scored.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return [
        doc for _, _, doc in scored[:k]
    ] or chunks[:k]


# --------------------------------------------------
# MAIN QUESTION PAPER GENERATOR
# --------------------------------------------------

def generate_question_paper(
    pdf_texts,
    counts,
    extra_context=""
):

    # STEP 1: Validate question counts

    clean_counts = _clean_counts(counts)

    requested = sum(clean_counts.values())

    # STEP 2: Prepare PDF documents

    documents = []

    for item in pdf_texts or []:

        text = str(
            item.get("text") or ""
        ).strip()

        if text:

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": item.get(
                            "name",
                            "Uploaded PDF"
                        )
                    }
                )
            )

    if not documents:
        raise ValueError(
            "No readable text found in uploaded PDFs."
        )

    # STEP 3: Split documents into chunks

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=100,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError(
            "Could not create PDF document chunks."
        )

    # STEP 4: Retrieve relevant content

    query = (
        "Important syllabus concepts, definitions, "
        "processes, comparisons, examples and facts "
        "suitable for examination questions. "
        + (extra_context or "")
    )

    retrieved_docs = []

    use_fastembed = (
        os.getenv("USE_FASTEMBED", "0")
        .strip()
        .lower()
        in {"1", "true", "yes"}
    )

    if use_fastembed:

        try:

            cache_dir = (
                os.getenv("FASTEMBED_CACHE_PATH")
                or "/tmp/fastembed_cache"
            )

            os.makedirs(
                cache_dir,
                exist_ok=True
            )

            embeddings = FastEmbedEmbeddings(
                model_name=os.getenv(
                    "EMBEDDING_MODEL",
                    "BAAI/bge-small-en-v1.5"
                ),
                cache_dir=cache_dir,
                threads=1
            )

            vector_store = FAISS.from_documents(
                chunks,
                embeddings
            )

            retrieved_docs = vector_store.similarity_search(
                query,
                k=min(8, len(chunks))
            )

        except Exception as exc:

            logger.warning(
                "FastEmbed failed. Using TF-IDF: %s",
                exc
            )

    if not retrieved_docs:

        retrieved_docs = _tfidf_retrieve(
            chunks,
            query,
            k=min(8, len(chunks))
        )

    # STEP 5: Build reference context

    context = "\n\n".join(

        f"[Source: {doc.metadata.get('source', 'PDF')}]\n"
        f"{doc.page_content}"

        for doc in retrieved_docs

    ).strip()

    if not context:
        raise ValueError(
            "No relevant PDF content retrieved."
        )

    context = context[:MAX_CONTEXT_CHARS]

    # STEP 6: Configure Groq

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing."
        )

    model_name = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b"
    ).strip()

    llm = _make_llm(
        api_key,
        model_name
    )

    # STEP 7: Prepare generation prompt

    system_prompt = """
You are an expert examination question paper setter.

Use only the supplied PDF reference material.

Generate a complete examination question paper.

Return one valid JSON object only.

Required JSON structure:

{
    "sections": [
        {
            "marks": 1,
            "questions": [
                {
                    "question": "Question text",
                    "options": [],
                    "answer": "Correct answer",
                    "explanation": "Short explanation",
                    "source": "PDF filename"
                }
            ]
        }
    ]
}

RULES:

1. Generate exactly the requested number of questions.
2. Include every requested marks category.
3. Do not generate duplicate questions.
4. Do not repeat or rephrase the same question.
5. Use only information from uploaded PDFs.
6. Provide correct answers.
7. Include useful explanations.
8. For MCQs, provide exactly four options.
9. For non-MCQ questions, options must be an empty array.
10. Match answer depth to the marks.
11. Keep answers concise and relevant.
12. Never invent facts not supported by the PDF.
13. Return JSON only, without markdown.
""".strip()

    human_prompt = """
REQUESTED QUESTION COUNTS:

{counts}

ADDITIONAL USER INSTRUCTIONS:

{extra_context}

REFERENCE MATERIAL FROM UPLOADED PDFS:

{context}

Generate the complete question paper now.

Ensure that every requested marks category is included
and the exact requested question counts are followed.
""".strip()

    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=system_prompt),
        ("human", human_prompt)
    ])

    # STEP 8: Generate entire paper in ONE API request

    try:

        messages = prompt.format_messages(
            counts=json.dumps(clean_counts),
            extra_context=(
                extra_context
                or "No additional instructions."
            ),
            context=context
        )

        response = llm.invoke(messages)

        response_text = _response_to_text(
            getattr(
                response,
                "content",
                None
            )
        )

        if not response_text:

            raise RuntimeError(
                "Groq returned an empty response."
            )

        parsed = _extract_json(response_text)

        sections = parsed.get(
            "sections",
            []
        )

        if not isinstance(sections, list):

            raise RuntimeError(
                "Invalid question paper sections."
            )

        # STEP 9: Organize generated questions

        section_map = {}

        for section in sections:

            if not isinstance(section, dict):
                continue

            try:
                mark = int(section.get("marks"))

            except (TypeError, ValueError):
                continue

            if mark not in MARKS_LIST:
                continue

            section_map[mark] = section.get(
                "questions",
                []
            )

        all_sections = []

        for mark in MARKS_LIST:

            wanted = clean_counts[str(mark)]

            if wanted == 0:
                continue

            questions = section_map.get(
                mark,
                []
            )

            if not isinstance(questions, list):

                raise RuntimeError(
                    f"Invalid {mark}-mark question section."
                )

            # STEP 10: Verify question counts

            if len(questions) != wanted:

                raise RuntimeError(
                    f"Expected {wanted} questions for "
                    f"{mark}-mark category, but received "
                    f"{len(questions)}. Please try again."
                )

            validated_questions = [

                _validate_question(
                    question,
                    mark
                )

                for question in questions

            ]

            all_sections.append({
                "marks": mark,
                "questions": validated_questions
            })

        # STEP 11: Final validation

        actual = sum(
            len(section["questions"])
            for section in all_sections
        )

        if actual != requested:

            raise RuntimeError(
                f"Generated {actual} of "
                f"{requested} requested questions."
            )

        logger.info(
            "Successfully generated %s questions using %s",
            actual,
            model_name
        )

        return {
            "sections": all_sections
        }

    except Exception as exc:

        if _is_rate_limit_error(exc):

            raise RuntimeError(
                "Groq API rate limit reached. "
                "Please wait for the quota reset or "
                "use another available model."
            ) from exc

        logger.exception(
            "Question paper generation failed."
        )

        raise
