# AI News Research Assistant

AI News Research Assistant is a full-stack retrieval-augmented generation (RAG) application that turns news articles and reports into a searchable knowledge base. Users can load one or more article URLs, process the source content, and ask research questions without reloading the documents for every request.

The project includes a React interface, a FastAPI backend, a LangChain RAG pipeline, Chroma vector stores, Google or Hugging Face embeddings, and Groq-hosted Llama language models. A Streamlit interface is also included as an alternative frontend.

---

## Features

- **Multi-source research** - Load multiple news, article, or report URLs in one session.
- **Browser-based web scraping** - Selenium runs a headless Chrome browser and BeautifulSoup extracts visible page text.
- **RAG question answering** - Relevant document chunks are retrieved and sent to the Groq Llama model for grounded answers.
- **Choice of embeddings** - Select Google Gemini embeddings or Hugging Face `all-mpnet-base-v2`.
- **Session-based processing** - Each source set receives a UUID session with independent status, vector store, and query history.
- **Asynchronous document loading** - FastAPI creates the session immediately and processes documents in the background.
- **Live processing status** - The React frontend polls session status and displays scraping, splitting, embedding, and indexing stages.
- **Intelligence briefings** - Answers are prompted for structured, objective analysis with an executive summary, key facts, developments, implications, and outlook.
- **Query history** - FastAPI stores session history in memory, while React also persists recent queries in browser `localStorage`.
- **History search and re-asking** - React users can filter previous questions and run them again.
- **Dark and light themes** - The React UI includes a theme toggle and remembers the preference.
- **Interactive API documentation** - Swagger UI and ReDoc are available from the running FastAPI server.
- **Streamlit alternative** - `backend/st_demo.py` provides a complete Streamlit workflow, query history, and processing metadata.

---

## System Architecture

```mermaid
flowchart LR
    U[User] --> R[React + Vite UI]
    U --> S[Streamlit UI]

    R -->|POST /sessions/create| API[FastAPI Server]
    R -->|GET status / info| API
    R -->|POST ask question| API
    S --> SCRAPER

    API --> SCRAPER[Selenium + BeautifulSoup Scraper]
    SCRAPER --> PAGES[Source HTML / Extracted Text]
    PAGES --> DOC[LangChain Documents]
    DOC --> SPLIT[Recursive Character Splitter]

    SPLIT -->|1000-character chunks<br/>200-character overlap| EMBED[Embedding Layer]
    EMBED --> GOOGLE[Google Gemini Embeddings]
    EMBED --> HF[Hugging Face MPNet Embeddings]

    GOOGLE --> CHROMA[Chroma Vector Store]
    HF --> CHROMA
    CHROMA --> RET[Similarity Retriever - Top 3]
    RET -->|Relevant context| GROQ[Groq Llama 3.3 70B]
    GROQ --> ANSWER[Structured Intelligence Briefing]
    ANSWER --> API
    API --> R
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| `react-frontend/` | Interactive source loader, processing stages, answer display, session controls, and local query history |
| `backend/server.py` | REST API, session lifecycle, background processing, Pydantic models, CORS, and query history |
| `backend/utils.py` | Headless Chrome scraping and visible text extraction |
| `backend/store.py` | Embedding selection, Chroma vector database creation, and similarity retriever construction |
| `backend/agents.py` | Groq chat model configuration and LangChain RAG chain |
| `backend/st_demo.py` | Independent Streamlit frontend for the same scraping and RAG workflow |
| `backend/main.py` | Uvicorn entry point for local development |

---

## System Workflow

1. The user enters one or more URLs and chooses Google Gemini or Hugging Face embeddings.
2. React sends `POST /sessions/create` to FastAPI.
3. FastAPI creates an in-memory session and starts background document processing.
4. Selenium opens each URL in headless Chrome, waits for dynamic content, and extracts page text with BeautifulSoup.
5. Successfully scraped text is converted into LangChain `Document` objects.
6. Documents are split into 1,000-character chunks with a 200-character overlap.
7. Each chunk is embedded and indexed in a persistent Chroma collection.
8. The session becomes `ready` and exposes a similarity retriever configured to return the three closest chunks.
9. The user submits a question through React or the API.
10. The enhanced research prompt is combined with the retrieved context.
11. Groq's `llama-3.3-70b-versatile` model generates a structured answer.
12. The answer and question are stored in the session history and returned to the frontend.

---

## Implementation Details

### Document Processing

- Scraping uses Selenium with a headless Chrome configuration and a 60-second page-load timeout.
- The scraper waits three seconds after navigation before reading the page source.
- Extraction uses `BeautifulSoup(...).get_text(separator="\n", strip=True)`.
- Text splitting uses `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`.
- The retriever uses vector similarity search and retrieves `k=3` chunks.
- A Chroma database is persisted in `Chroma_Store/` for Google embeddings or `hf_Chroma_Store/` for Hugging Face embeddings.

### Generation Pipeline

The LangChain RAG chain passes the user's question and retrieved context through this flow:

```text
question
  -> similarity retrieval
  -> document text formatting
  -> research prompt
  -> Groq Llama 3.3 70B
  -> parsed text answer
```

The model is instructed to answer only from the supplied context and to return `"I don't know"` when the context does not contain the answer.

### Session Storage

FastAPI keeps sessions in a Python dictionary in memory. A session contains:

- UUID
- processing status
- submitted URLs
- selected embedding model
- vector store and retriever
- source and chunk counts
- query history
- creation time

This is suitable for local development and demonstrations. Restarting the server clears all sessions.

---

## Technology Stack

| Area | Technology |
|---|---|
| Frontend | React 19, Vite 7, Tailwind CSS 4, Lucide icons |
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| Web scraping | Selenium, Chrome Headless, BeautifulSoup 4 |
| RAG framework | LangChain |
| Embeddings | Google Gemini Embeddings, Hugging Face Sentence Transformers |
| Vector database | ChromaDB |
| Language model | Groq `llama-3.3-70b-versatile` |
| Alternative UI | Streamlit |

---

## Project Structure

```text
News-Research-Assistant/
├── backend/
│   ├── agents.py       # Groq/Gemini model setup and RAG chain
│   ├── main.py         # Uvicorn entry point
│   ├── server.py       # FastAPI application and REST endpoints
│   ├── st_demo.py      # Streamlit frontend
│   ├── store.py        # Embedding and Chroma vector-store logic
│   └── utils.py        # Selenium and BeautifulSoup scraper
├── react-frontend/
│   ├── src/
│   │   ├── App.jsx     # Main React application
│   │   ├── App.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── Chroma_Store/       # Google embedding data
├── sample_Chroma_Store/
├── requirements.txt    # Python dependencies
├── sample.txt
└── test_sample.py
```

---

## Prerequisites

- Python 3.10 or newer
- Node.js 18 or newer
- npm
- Google Chrome
- ChromeDriver available on `PATH`
- Groq API key
- Google API key when using Google Gemini embeddings

ChromeDriver is usually required to match the installed Chrome version. Selenium Manager may also resolve a compatible driver automatically, depending on the Selenium and Chrome setup.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Sabarna18/News-Research-Assistant.git
cd News-Research-Assistant
```

### 2. Configure Python

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the repository root or in `backend/`:

```dotenv
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
```

`GROQ_API_KEY` is required for answer generation. `GOOGLE_API_KEY` is required only when Gemini embeddings are selected. Set the Hugging Face option to avoid Google embedding API calls.

---

## Running the Application

### Start the FastAPI backend

```bash
cd backend
python main.py
```

The backend is served at:

- API: `http://localhost:8001`
- Swagger UI: `http://localhost:8001/docs`
- ReDoc: `http://localhost:8001/redoc`

You can also start it directly with Uvicorn:

```bash
cd backend
uvicorn server:app --host 0.0.0.0 --port 8001 --reload
```

### Start the React frontend

Open a second terminal:

```bash
cd react-frontend
npm install
npm run dev
```

Vite will print the local frontend URL, normally `http://localhost:5173`.

### Start the Streamlit frontend

Open a third terminal:

```bash
cd backend
streamlit run st_demo.py
```

---

## Using the Application

1. Open the React frontend.
2. Select **Google Gemini** or **Hugging Face MPNet** embeddings.
3. Enter at least one valid URL.
4. Use the add and remove controls to manage source fields.
5. Select **Load Documents**.
6. Wait until the session reaches the ready state.
7. Enter a research question and press Enter or select **Ask**.
8. Review the generated briefing, source count, and processing statistics.
9. Search or re-ask previous questions from the history panel.
10. Select **Reset** to delete the backend session and clear the active frontend state.

---

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Health check |
| `GET` | `/health` | Detailed health response |
| `POST` | `/sessions/create` | Create a session and begin document processing |
| `GET` | `/sessions/{session_id}/status` | Get processing status and counts |
| `GET` | `/sessions/{session_id}/info` | Get session metadata and query history |
| `POST` | `/sessions/{session_id}/ask` | Ask a question about the loaded sources |
| `GET` | `/sessions/{session_id}/history` | Retrieve session query history |
| `DELETE` | `/sessions/{session_id}` | Delete a session |
| `GET` | `/sessions` | List active sessions |
| `GET` | `/embedding-models` | List supported embeddings |

### Create a session

```bash
curl -X POST "http://localhost:8001/sessions/create" \
  -H "Content-Type: application/json" \
  -d '{
    "urls": [
      "https://example.com/news/article-one",
      "https://example.com/news/article-two"
    ],
    "embedding_model": "models/gemini-embedding-001"
  }'
```

### Check processing status

```bash
curl "http://localhost:8001/sessions/YOUR_SESSION_ID/status"
```

### Ask a question

```bash
curl -X POST "http://localhost:8001/sessions/YOUR_SESSION_ID/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "YOUR_SESSION_ID",
    "question": "What are the main developments and their likely impact?"
  }'
```

---

## Functional Overview

### React Frontend

- Dynamic URL fields
- Google and Hugging Face embedding selection
- Session status polling
- Four-stage processing visualization
- Source, chunk, document, and question metrics
- Structured answer rendering
- Searchable query history
- Re-ask support
- Local history persistence
- Light/dark theme persistence
- Toast and error notifications
- Session reset and backend deletion

### FastAPI Backend

- Session creation and UUID tracking
- URL validation with Pydantic
- Background scraping and indexing
- In-memory session registry
- Processing and error status
- Session information and history APIs
- CORS middleware
- JSON error handlers
- Swagger and ReDoc documentation

### Streamlit Frontend

- Dynamic source URL fields
- Embedding model selection
- Step-by-step loading progress
- Session-like Streamlit state
- Structured intelligence briefings
- Source attribution
- Query history
- Reset workflow

---

## Development Notes

- FastAPI sessions are in memory and are not shared across server processes.
- React expects the backend at `http://localhost:8001`. Change `API_BASE_URL` in `react-frontend/src/App.jsx` for a different host or port.
- The React frontend uses browser `localStorage` for history and theme preferences.
- Scraping quality depends on each website's structure and access controls.
- Some websites block automated browsers or omit article content from the rendered HTML.
- The current scraper extracts all visible page text rather than isolating the article body.
- CORS is currently configured with `allow_origins=["*"]`; production deployments should restrict allowed origins.
- The API is intended for local or trusted deployments until authentication and persistent storage are added.

---

## Troubleshooting

### Chrome or ChromeDriver fails to start

Install or update Google Chrome and make sure ChromeDriver matches the installed Chrome version and is available on `PATH`.

### Groq authentication errors

Verify that `GROQ_API_KEY` is set in the shell or `.env` file used to start the backend.

### Gemini embedding authentication errors

Verify `GOOGLE_API_KEY`, or switch the embedding selector to **Hugging Face MPNet**.

### Backend cannot be reached from React

Confirm that FastAPI is running on port `8001` and that `API_BASE_URL` in `react-frontend/src/App.jsx` matches the backend address.

### A source fails to process

Check whether the URL is publicly accessible, allows Selenium, and loads JavaScript content correctly. The backend marks the session with an error if document processing raises an exception.

---

## License

No license is currently specified in this repository. Add an appropriate `LICENSE` file before distributing or deploying the project publicly.
