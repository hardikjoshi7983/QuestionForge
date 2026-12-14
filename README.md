# QuestionForge — AI Question Paper Generator

QuestionForge is my first **Generative AI (GenAI) + Retrieval-Augmented Generation (RAG)** project. It turns selectable-text PDF notes into a question paper with model answers and explanations.

The app uses RAG to retrieve relevant passages from uploaded PDFs and provide them to a Groq-hosted language model as grounding context. This helps the model make questions from the supplied study material instead of relying only on general knowledge.

> This is a learning project and local development starter. Review generated questions and answers before using them in a real exam.

## What it does

- Accepts one or more PDF files (40 MB combined maximum).
- Lets you choose question counts for 1, 2, 3, 4, 5, and 10 mark categories.
- Accepts optional paper title and extra instructions.
- Retrieves relevant text from the uploaded material using embeddings and FAISS.
- Generates questions, answer choices where appropriate, model answers, explanations, and source labels with Groq.
- Retries incomplete responses and generates in smaller batches to reduce truncation.
- Shows a generated paper, lets you reveal answers, and downloads questions or questions with answers as TXT files.
- Stores generated papers and their metadata in MySQL.

## How the RAG flow works

```mermaid
flowchart LR
    A[Upload PDFs] --> B[Extract selectable text with PyMuPDF]
    B --> C[Split text into overlapping chunks]
    C --> D[Create embeddings]
    D --> E[Build a FAISS index]
    E --> F[Retrieve relevant chunks]
    F --> G[Generate question batches with Groq]
    G --> H[Validate question count and structure]
    H --> I[Save paper in MySQL]
```

For every generation request, the app creates embeddings and a FAISS index from the uploaded PDFs, retrieves relevant chunks, then calls Groq for each batch. Short-answer categories are grouped in batches of up to six; 5- and 10-mark questions use batches of up to three because their answers are longer. Failed or incomplete batches are retried and can be split into smaller batches.

## Technology

- **Backend:** Python, FastAPI, Uvicorn
- **Frontend:** HTML, CSS, JavaScript, Jinja2 templates
- **LLM provider:** Groq API via `langchain-groq`
- **RAG:** LangChain, Hugging Face sentence-transformers embeddings, FAISS
- **PDF text extraction:** PyMuPDF
- **Database:** MySQL with SQLAlchemy and PyMySQL

## Project structure

```text
ai_question_paper_generator/
├── app.py                 # FastAPI routes, PDF upload, persistence, downloads
├── rag_pipeline.py        # Chunking, retrieval, Groq generation and validation
├── database.py            # SQLAlchemy model for generated papers
├── schema.sql              # Creates the MySQL database
├── requirements.txt        # Python dependencies
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── configure.html
│   └── result.html
└── static/
    ├── css/style.css
    └── js/
        ├── main.js
        └── upload.js
```

## Requirements

- Python 3.10 or newer
- MySQL Server
- A Groq API key
- Internet access on the first run to download the Hugging Face embedding model and to call Groq

## Setup on Windows

Open PowerShell in the project folder.

### 1. Create and activate a virtual environment

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the environment's Python directly instead:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Create the database

Start your MySQL server, then run the SQL in `schema.sql` using MySQL Workbench or the MySQL command line. The script creates the `question_paper_generator` database. The app creates the `papers` table at startup through SQLAlchemy.

### 4. Configure environment variables

Create a file named `.env` in the project root. Do not commit it or share its contents.

```env
GROQ_API_KEY=replace_with_your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
GROQ_MAX_OUTPUT_TOKENS=8192
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
DATABASE_URL=mysql+pymysql://root:YOUR_MYSQL_PASSWORD@localhost:3306/question_paper_generator
```

Replace the Groq key and MySQL credentials with your own. If your MySQL password contains URL-reserved characters such as `@`, `#`, `/`, or `:`, URL-encode the password in `DATABASE_URL`.

`GROQ_MODEL` defaults to `openai/gpt-oss-120b` in the code. Use a model ID available to your Groq account. `GROQ_MAX_OUTPUT_TOKENS` defaults to `8192`; only change it if you understand the output limits of your selected model.

### 5. Start the app

```powershell
.venv\Scripts\python.exe -m uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. FastAPI's interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Setup on macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create the MySQL database using `schema.sql`, create a `.env` file as shown above, then start the app:

```bash
uvicorn app:app --reload
```

## Using the app

1. Open the home page and choose **Start forging**.
2. Upload one or more text-based PDFs.
3. Set the number of questions for each marks category. At least one question is required; each category allows up to 30.
4. Optionally enter a paper title and additional instructions.
5. Generate the paper. The app checks that the requested number of questions was returned before saving it.
6. On the result page, reveal the model answers or download the questions and answer key as TXT files.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Authenticates requests to Groq | Required |
| `GROQ_MODEL` | Groq model ID | `openai/gpt-oss-120b` |
| `GROQ_MAX_OUTPUT_TOKENS` | Maximum generation output token allowance | `8192` |
| `EMBEDDING_MODEL` | Hugging Face sentence-transformers model used for retrieval | `sentence-transformers/all-MiniLM-L6-v2` |
| `DATABASE_URL` | SQLAlchemy MySQL connection string | Local fallback in `app.py`; set your own in `.env` |

## Troubleshooting

### `GROQ_API_KEY is missing`

Check that `.env` is in the same folder as `app.py`, that the variable is spelled exactly `GROQ_API_KEY`, and that the key is not surrounded by extra quotes or spaces.

### Groq returns an empty or incomplete response

The pipeline retries batches and can split a failed batch into smaller requests. If it still fails, check your network connection, Groq account/model availability, and API limits. You can also request fewer questions at a time. The application logs more detail in the terminal running Uvicorn.

### MySQL connection fails

Check that MySQL Server is running, the database exists, and the username/password in `DATABASE_URL` are correct. Make sure the database name is `question_paper_generator` unless you change the connection string and `schema.sql`.

### First request takes a long time

On first use, `sentence-transformers/all-MiniLM-L6-v2` may need to download and load. Each paper generation also extracts and embeds the uploaded PDF text, builds a temporary FAISS index, and makes multiple Groq calls. Larger papers take longer because long-answer questions are generated in smaller batches.

### PDF uploads but no text is found

The current pipeline extracts selectable text. Scanned PDFs made from page images need OCR before they can be used. Check that the PDF text can be selected and copied.

## Learning notes

- **GenAI** is the language model's generation of new questions, answers, and explanations.
- **RAG** retrieves relevant passages from the uploaded PDFs and includes them in the model prompt.
- **Embeddings** represent text chunks as vectors so semantically related passages can be retrieved.
- **FAISS** searches those vectors for passages related to the generation query.
- This project uses a pretrained embedding model; it does not train or fine-tune an AI model.

## Data and security notes

- Uploaded PDF bytes are processed for the generation request and are not saved as PDF files by this app.
- Generated paper data, title, filenames, and optional instructions are stored in MySQL.
- Keep `.env` private. The repository's `.gitignore` excludes it.
- This project is intended for local learning and development. Before public deployment, add authentication, rate limiting, CSRF protection, upload-size enforcement at the web server, background job handling, and appropriate privacy controls.
- Always review AI-generated questions and answers for correctness, coverage, and suitability.


