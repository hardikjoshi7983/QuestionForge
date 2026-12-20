# QuestionForge — AI Question Paper Generator

QuestionForge is a **Generative AI (GenAI) + Retrieval-Augmented Generation (RAG)** application that transforms selectable-text PDF study materials into structured question papers with model answers and explanations.

The application uses a RAG pipeline to extract, split, and retrieve relevant information from uploaded PDF documents. The retrieved content is provided to a Groq-hosted Large Language Model (LLM) as contextual grounding, helping generate questions based on the user's study materials.

QuestionForge uses **TF-IDF retrieval by default** for lightweight document retrieval and supports an optional FastEmbed + FAISS retrieval approach.

## Features

- **Multiple PDF Uploads:** Upload one or more PDF files with a combined maximum size of 40 MB.
- **Custom Question Configuration:** Select the number of questions for 1, 2, 3, 4, 5, and 10-mark categories.
- **Custom Paper Details:** Provide an optional question paper title and additional generation instructions.
- **PDF Text Extraction:** Extract selectable text from uploaded PDF documents using PyMuPDF.
- **Text Chunking:** Divide extracted PDF content into smaller overlapping chunks using RecursiveCharacterTextSplitter.
- **Lightweight Retrieval:** Retrieve relevant document chunks using a custom TF-IDF retrieval implementation.
- **Optional Vector Retrieval:** Support FastEmbed embeddings and FAISS similarity search.
- **AI Question Generation:** Generate questions, answer choices, model answers, explanations, and source labels using Groq-hosted LLMs.
- **Single-Request Generation:** Generate all requested marks categories in one Groq API request instead of sequential batch requests.
- **JSON Response Handling:** Parse, repair, normalize, and validate LLM-generated JSON responses.
- **Question Validation:** Verify generated question counts and organize questions according to their marks.
- **Interactive Results:** View generated questions and reveal their model answers.
- **Download Options:** Export question papers and answer keys as TXT files.
- **Database Persistence:** Store generated question papers and associated metadata in MySQL.

## How the RAG Pipeline Works

QuestionForge follows a Retrieval-Augmented Generation workflow to generate examination questions grounded in uploaded study materials.

```mermaid
flowchart TD
    A[Upload PDF Documents] --> B[Extract Text Using PyMuPDF]
    B --> C[Split Text into Overlapping Chunks]
    C --> D{Retrieval Method}
    D -->|Default| E[TF-IDF Retrieval]
    D -->|Optional| F[FastEmbed Embeddings]
    F --> G[FAISS Vector Index]
    G --> H[Retrieve Relevant Chunks]
    E --> H
    H --> I[Build Reference Context]
    I --> J[Construct LLM Prompt]
    J --> K[Groq LLM - Single API Request]
    K --> L[Parse and Repair JSON]
    L --> M[Normalize Response Structure]
    M --> N[Validate Questions and Counts]
    N --> O[Save Generated Paper in MySQL]
    O --> P[Display Results and Export TXT]
```

### RAG Workflow Explanation

1. **Document Upload:** Users upload one or more selectable-text PDF files.
2. **Text Extraction:** PyMuPDF extracts textual content from the uploaded documents.
3. **Text Chunking:** RecursiveCharacterTextSplitter divides the extracted text into smaller chunks with overlapping content to preserve contextual continuity.
4. **Document Retrieval:** The application uses TF-IDF retrieval by default to identify relevant chunks based on the generation query.
5. **Optional Embedding Generation:** When enabled, FastEmbed converts document chunks into numerical vector representations.
6. **Vector Indexing:** FAISS creates a vector index and performs similarity-based retrieval when the optional embedding approach is enabled.
7. **Context Construction:** Retrieved passages are combined with their source filenames and prepared as reference material.
8. **Prompt Construction:** Retrieved content, requested question counts, and additional user instructions are incorporated into the LLM prompt.
9. **LLM Generation:** A Groq-hosted language model generates the requested question paper in one API request.
10. **JSON Processing:** The application extracts, parses, repairs, and normalizes the LLM response into the expected JSON structure.
11. **Response Validation:** The application checks marks categories, question structure, and the exact requested question counts.
12. **Database Storage:** Successfully generated question papers and associated metadata are stored in MySQL.

### Retrieval Strategy

QuestionForge supports two retrieval approaches.

**1. TF-IDF Retrieval (Default)**

The default retrieval approach uses a lightweight custom TF-IDF implementation.

- Tokenizes the extracted document chunks.
- Calculates term frequency and inverse document frequency.
- Computes similarity scores between the retrieval query and document chunks.
- Ranks chunks according to their relevance.
- Selects the most relevant chunks as LLM context.

This approach avoids downloading an embedding model and reduces cold-start overhead in serverless environments.

**2. FastEmbed + FAISS (Optional)**

The application also supports embedding-based retrieval.

- FastEmbed generates numerical embeddings for document chunks.
- FAISS creates a vector index.
- Similarity search retrieves relevant chunks.
- Retrieved passages are supplied to the Groq LLM.

This retrieval method can be enabled through the `USE_FASTEMBED` environment variable.

### Optimized Question Generation

The previous implementation used sequential batch generation, where different marks categories were generated through multiple Groq API requests.

The updated pipeline uses a single structured generation request.

- Collects all requested question counts.
- Retrieves relevant PDF context.
- Constructs one combined prompt.
- Sends one generation request to Groq.
- Parses and normalizes the returned JSON.
- Validates every marks category and its question count.

This reduces the number of sequential API calls and removes the previous batch retry and splitting mechanism.

**Note:** Single-request generation can still encounter output-token limits or deployment timeouts when generating large question papers. The application reports incomplete or invalid responses instead of silently accepting them.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| ASGI Server | Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Template Engine | Jinja2 |
| LLM Provider | Groq API |
| LLM Integration | LangChain Groq |
| RAG Framework | LangChain components |
| Default Retrieval | Custom TF-IDF |
| Optional Embeddings | FastEmbed |
| Optional Vector Search | FAISS |
| PDF Processing | PyMuPDF |
| Text Chunking | RecursiveCharacterTextSplitter |
| JSON Processing | JSON, json_repair |
| Database | MySQL |
| ORM | SQLAlchemy |
| Database Driver | PyMySQL |
| Deployment | Vercel |

## Project Structure

```text
QuestionForge/
│
├── app.py
├── question_generator.py
├── database.py
├── schema.sql
├── requirements.txt
├── .env
├── .gitignore
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── configure.html
│   └── result.html
│
└── static/
    ├── css/
    │   └── style.css
    │
    └── js/
        ├── main.js
        └── upload.js
```

### Main Files

- `app.py` — Handles FastAPI routes, PDF uploads, database persistence, and download functionality.
- `question_generator.py` — Implements document chunking, TF-IDF retrieval, optional FastEmbed + FAISS retrieval, Groq integration, JSON processing, and question validation.
- `database.py` — Defines SQLAlchemy database models and database connections.
- `schema.sql` — Contains SQL statements for creating the MySQL database.
- `requirements.txt` — Contains project dependencies.
- `templates/` — Contains Jinja2 HTML templates.
- `static/` — Contains frontend stylesheets and JavaScript files.

## Requirements

Before running the project, ensure you have:

- Python 3.10 or newer.
- MySQL Server.
- A valid Groq API key.
- Internet connectivity for Groq API requests.
- Internet connectivity for initial FastEmbed model downloads if optional embedding retrieval is enabled.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd QuestionForge
```

Replace the repository URL with your actual GitHub repository URL.

### 2. Create a Virtual Environment

**Windows (PowerShell):**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks environment activation, use the virtual environment's Python executable directly.

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure MySQL Database

1. Start your MySQL Server.
2. Open MySQL Workbench or the MySQL command-line client.
3. Execute the SQL statements in `schema.sql`.
4. The script creates the `question_paper_generator` database.
5. The application creates the required tables through SQLAlchemy at startup, if configured to do so.

### 5. Configure Environment Variables

Create a `.env` file in the root directory.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

GROQ_MAX_OUTPUT_TOKENS=15000
GROQ_MAX_CONTEXT_CHARS=6000

USE_FASTEMBED=0

DATABASE_URL=mysql+pymysql://root:YOUR_MYSQL_PASSWORD@localhost:3306/question_paper_generator
```

Replace the placeholder values with your actual credentials.

**Environment Variable Explanation:**

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key for Groq authentication |
| `GROQ_MODEL` | Groq-hosted LLM model identifier |
| `GROQ_MAX_OUTPUT_TOKENS` | Maximum output token allowance |
| `GROQ_MAX_CONTEXT_CHARS` | Maximum reference context length |
| `USE_FASTEMBED` | Enables optional FastEmbed + FAISS retrieval when set to `1` |
| `DATABASE_URL` | MySQL database connection string |

**Security:** Never upload your `.env` file or expose API keys and database credentials on GitHub. Ensure `.env` is included in `.gitignore`.

### 6. Run the Application

**Windows:**

```powershell
.venv\Scripts\python.exe -m uvicorn app:app --reload
```

**macOS / Linux:**

```bash
uvicorn app:app --reload
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

FastAPI interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## How to Use QuestionForge

1. Open the QuestionForge home page.
2. Click **Start Forging** to begin.
3. Upload one or more selectable-text PDF documents.
4. Configure the number of questions for each marks category.
5. Enter an optional paper title and additional instructions.
6. Click the generate button to start the RAG pipeline.
7. The application extracts PDF text, divides it into chunks, and retrieves relevant passages.
8. Groq generates the complete question paper using the retrieved reference context.
9. View the generated questions and reveal model answers when required.
10. Download the question paper or the complete question paper with answers in TXT format.

### Question Configuration

| Marks Category | Maximum Questions |
|---|---:|
| 1 Mark | 30 |
| 2 Marks | 30 |
| 3 Marks | 30 |
| 4 Marks | 30 |
| 5 Marks | 30 |
| 10 Marks | 30 |

At least one question must be requested.

## JSON Response Processing

The application expects the LLM to return a structured JSON object containing marks categories and their respective questions.

Example:

```json
{
  "sections": [
    {
      "marks": 1,
      "questions": [
        {
          "question": "What is Python?",
          "options": [],
          "answer": "Python is a programming language.",
          "explanation": "Python is a high-level programming language.",
          "source": "python_notes.pdf"
        }
      ]
    }
  ]
}
```

The response-processing pipeline performs the following operations:

1. Extracts JSON from the LLM response.
2. Removes markdown code fences when present.
3. Parses the JSON response.
4. Attempts JSON repair using `json_repair` when standard parsing fails.
5. Normalizes supported response structures.
6. Validates the sections and questions.
7. Checks the requested question counts for each marks category.
8. Returns the validated question paper to the application.

## Deployment Considerations

QuestionForge can be deployed using Vercel with the required environment variables configured in the project settings.

The optimized generation pipeline reduces sequential Groq API requests by generating all requested marks categories in one request.

However, large question papers can still exceed model output limits or serverless execution limits.

For production deployment, background job processing, generation-status tracking, and asynchronous result retrieval are recommended.

## Troubleshooting

### Groq API Key Missing

- Check that `.env` exists in the project root.
- Verify that `GROQ_API_KEY` is spelled correctly.
- Ensure that the API key is valid.

### Groq Model Not Found

- Verify that the configured model identifier is correct.
- Check whether the model is currently available to your Groq account.
- Update `GROQ_MODEL` if the configured model is unavailable.

### Invalid JSON Response

- Check the Vercel runtime logs or local terminal logs.
- Inspect the raw Groq response.
- Verify that the response contains a valid `sections` array.
- Reduce the requested number of questions if the response is being truncated.

### Groq API Rate Limit

- Check your Groq API usage and quota.
- Verify the model's rate limits.
- Wait for the applicable quota reset if necessary.

### MySQL Connection Error

- Ensure MySQL Server is running.
- Verify the database name and credentials.
- Confirm that the `question_paper_generator` database exists.

### First Request Takes Longer

With the default configuration, TF-IDF retrieval does not require downloading an embedding model.

When FastEmbed is enabled, the first request may take longer because the embedding model needs to be downloaded and initialized.

PDF processing and Groq generation time also depend on document size and requested question counts.

### PDF Uploads but No Text Is Extracted

The current implementation supports selectable-text PDFs. Scanned documents containing only page images require OCR processing before they can be used.

## Key Concepts Demonstrated

- **Generative AI:** Uses Large Language Models to generate questions, answers, and explanations.
- **Retrieval-Augmented Generation:** Supplies retrieved document passages to an LLM as contextual grounding.
- **Text Chunking:** Divides large documents into smaller overlapping sections for retrieval.
- **TF-IDF:** Uses term frequency and inverse document frequency to rank relevant text chunks.
- **Embeddings:** Converts text into numerical vector representations.
- **FastEmbed:** Provides optional embedding generation using a pretrained model.
- **FAISS:** Performs vector similarity search when optional embedding retrieval is enabled.
- **LangChain:** Integrates document processing, retrieval, prompts, and LLM components.
- **Prompt Engineering:** Structures instructions and retrieved context to guide question generation.
- **JSON Validation:** Ensures the generated response follows the expected structure and question counts.

## Data and Security

- Uploaded PDF files are processed during generation and are not permanently stored as PDF files by the application.
- Generated papers, filenames, titles, and optional instructions are stored in MySQL.
- Environment variables and API credentials should remain private.
- The current application is intended as an educational project and learning implementation.
- Production deployments should include authentication, rate limiting, secure upload handling, and appropriate privacy controls.

## Future Improvements

- Background processing for large question papers.
- Generation progress tracking.
- Support for scanned PDFs using OCR.
- Export generated question papers to PDF and DOCX.
- Question difficulty-level selection.
- Subject-wise and topic-wise question generation.
- User authentication and paper history.
- Improved source attribution and answer verification.
- More advanced retrieval and reranking strategies.

## Disclaimer

QuestionForge is an educational learning project. AI-generated questions, answers, and explanations may contain inaccuracies. Always verify generated content against the original study material before using it in an actual examination.

---

**Built as a hands-on learning project to explore Generative AI, Retrieval-Augmented Generation, document retrieval, LLM integration, and full-stack AI application development.**
