# QuestionForge — AI Question Paper Generator

QuestionForge is a **Generative AI (GenAI) + Retrieval-Augmented Generation (RAG)** application that transforms selectable-text PDF study materials into structured question papers with model answers and explanations.

The application uses RAG to retrieve relevant passages from uploaded PDFs and provides them as contextual grounding to a Groq-hosted Large Language Model (LLM). This helps generate questions based on the user's study material rather than relying entirely on the model's general knowledge.

> **Note:** This is a learning project and local development starter. Generated questions and answers should be reviewed before being used in an actual examination.

## Features

- **Multiple PDF Uploads:** Upload one or more PDF files with a combined maximum size of 40 MB.
- **Custom Question Configuration:** Select the number of questions for 1, 2, 3, 4, 5, and 10 mark categories.
- **Custom Paper Details:** Provide an optional question paper title and additional generation instructions.
- **PDF Text Extraction:** Extract selectable text from uploaded PDF documents using PyMuPDF.
- **Semantic Retrieval:** Generate text embeddings using FastEmbed and retrieve relevant content through FAISS.
- **AI Question Generation:** Generate questions, answer choices where appropriate, model answers, explanations, and source labels using Groq-hosted LLMs.
- **Reliable Generation:** Use batch-based generation, response validation, retries, and smaller batches to handle incomplete LLM responses.
- **Interactive Results:** View generated questions and reveal their model answers.
- **Download Options:** Export question papers and answer keys as TXT files.
- **Database Persistence:** Store generated question papers and associated metadata in MySQL.

## How the RAG Pipeline Works

QuestionForge follows a Retrieval-Augmented Generation workflow to generate questions grounded in uploaded study materials.

```mermaid
flowchart TD
    A[Upload PDF Documents] --> B[Extract Text Using PyMuPDF]
    B --> C[Split Text into Overlapping Chunks]
    C --> D[Generate Embeddings Using FastEmbed]
    D --> E[Build FAISS Vector Index]
    E --> F[Retrieve Relevant Text Chunks]
    F --> G[Construct LLM Prompts]
    G --> H[Generate Questions Using Groq]
    H --> I[Validate Response Structure and Count]
    I --> J[Save Generated Paper in MySQL]
    J --> K[Display Results and Export TXT]
```

### RAG Workflow Explanation

1. **Document Upload:** Users upload one or more selectable-text PDF files.
2. **Text Extraction:** PyMuPDF extracts textual content from the uploaded documents.
3. **Text Chunking:** Extracted text is divided into smaller overlapping chunks to preserve contextual continuity.
4. **Embedding Generation:** FastEmbed converts text chunks into numerical vector representations.
5. **Vector Indexing:** FAISS creates a vector index to support similarity-based retrieval.
6. **Context Retrieval:** Relevant chunks are retrieved based on the question generation requirements.
7. **Prompt Construction:** Retrieved passages and user-defined instructions are incorporated into prompts.
8. **LLM Generation:** Groq-hosted language models generate questions, model answers, and explanations.
9. **Response Validation:** The application checks the generated question count and response structure. Incomplete batches are retried or divided into smaller batches.
10. **Database Storage:** Successfully generated question papers and metadata are stored in MySQL.

### Batch Generation Strategy

To reduce response truncation and improve generation reliability, QuestionForge generates questions in smaller batches.

- Short-answer categories are grouped into batches of up to 6 questions.
- Long-answer categories (5 and 10 marks) are grouped into batches of up to 3 questions.
- Failed or incomplete batches are retried.
- Larger failed batches can be divided into smaller requests.

For every generation request, the application extracts and embeds the uploaded PDF content, builds a temporary FAISS index, retrieves relevant passages, and sends multiple generation requests to Groq as required.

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
| RAG Framework | LangChain |
| Embedding Generation | FastEmbed |
| Vector Search | FAISS |
| PDF Processing | PyMuPDF |
| Database | MySQL |
| ORM | SQLAlchemy |
| Database Driver | PyMySQL |

## Project Structure

```text
ai_question_paper_generator/
│
├── app.py
├── rag_pipeline.py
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

- `app.py` — Handles FastAPI routes, PDF uploads, database persistence, and downloads.
- `rag_pipeline.py` — Implements text extraction, chunking, embeddings, retrieval, LLM generation, and response validation.
- `database.py` — Defines the SQLAlchemy database model and database connection.
- `schema.sql` — Creates the MySQL database.
- `requirements.txt` — Contains project dependencies.
- `templates/` — Contains the Jinja2 HTML templates.
- `static/` — Contains frontend stylesheets and JavaScript files.

## Requirements

Before running the project, ensure you have:

- Python 3.10 or newer.
- MySQL Server.
- A valid Groq API key.
- Internet connectivity for Groq API requests and initial embedding model downloads.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ai_question_paper_generator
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

Upgrade pip and install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure MySQL Database

1. Start your MySQL Server.
2. Open MySQL Workbench or the MySQL command-line client.
3. Execute the SQL statements in `schema.sql`.
4. The script creates the `question_paper_generator` database.
5. The application creates the `papers` table at startup through SQLAlchemy.

### 5. Configure Environment Variables

Create a `.env` file in the root directory.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
GROQ_MAX_OUTPUT_TOKENS=8192

DATABASE_URL=mysql+pymysql://root:YOUR_MYSQL_PASSWORD@localhost:3306/question_paper_generator
```

Replace the placeholder values with your actual credentials.

**Security:** Never upload your `.env` file or expose your API keys and database credentials on GitHub. Ensure `.env` is included in `.gitignore`.

The embedding model configuration should match the FastEmbed model configured in `rag_pipeline.py`, if your implementation exposes it through an environment variable.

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
7. Wait for the application to retrieve relevant passages and generate the question paper.
8. View the generated questions and reveal model answers when required.
9. Download the question paper or the complete question paper with answers in TXT format.

**Question Configuration:**

| Marks Category | Maximum Questions |
|---|---:|
| 1 Mark | 30 |
| 2 Marks | 30 |
| 3 Marks | 30 |
| 4 Marks | 30 |
| 5 Marks | 30 |
| 10 Marks | 30 |

At least one question must be requested.

## Configuration

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key for Groq authentication |
| `GROQ_MODEL` | Groq-hosted LLM model identifier |
| `GROQ_MAX_OUTPUT_TOKENS` | Maximum output token allowance |
| `DATABASE_URL` | MySQL database connection string |

The FastEmbed model is configured in the embedding component of the RAG pipeline. Use the same model configuration when modifying the project.

## Troubleshooting

### Groq API Key Missing

- Check that `.env` exists in the project root.
- Verify that `GROQ_API_KEY` is spelled correctly.
- Ensure that the API key is valid.

### Groq Returns Incomplete Responses

- Check your internet connection.
- Verify model availability and API limits.
- Reduce the number of requested questions.
- Check the terminal logs for generation errors.

### MySQL Connection Error

- Ensure MySQL Server is running.
- Verify the database name and credentials.
- Confirm that the `question_paper_generator` database exists.

### First Request Takes Longer

FastEmbed may need to download the configured embedding model during the first run. The application also processes uploaded PDFs, creates embeddings, builds a temporary FAISS index, and makes multiple Groq API requests.

### PDF Uploads but No Text Is Extracted

The current implementation supports selectable-text PDFs. Scanned documents containing only page images require OCR processing before they can be used.

## Key Concepts Demonstrated

- **Generative AI:** Uses LLMs to generate new questions, answers, and explanations.
- **Retrieval-Augmented Generation:** Supplies retrieved document passages to an LLM as contextual grounding.
- **Embeddings:** Converts text into numerical vectors for semantic representation.
- **FastEmbed:** Generates text embeddings using a pretrained embedding model.
- **FAISS:** Performs vector similarity search to retrieve relevant document chunks.
- **LangChain:** Integrates embedding, retrieval, and LLM components into the application.
- **Prompt Engineering:** Structures instructions and retrieved context to guide question generation.

## Data and Security

- Uploaded PDF files are processed during generation and are not permanently stored as PDF files by the application.
- Generated papers, filenames, titles, and optional instructions are stored in MySQL.
- Environment variables and API credentials should remain private.
- The current application is intended for local development and learning.

Before public deployment, consider adding authentication, rate limiting, CSRF protection, server-side upload-size enforcement, background job processing, and appropriate privacy controls.

## Future Improvements

- Support for scanned PDFs using OCR.
- Export generated question papers to PDF and DOCX.
- Question difficulty-level selection.
- Subject-wise and topic-wise question generation.
- User authentication and paper history.
- Improved source attribution and answer verification.

## Disclaimer

QuestionForge is an educational learning project. AI-generated questions, answers, and explanations may contain inaccuracies. Always verify the generated content against the original study material before using it in an examination.

---

**Built as a hands-on learning project to explore Generative AI, Retrieval-Augmented Generation, semantic search, and full-stack AI application development.**
