from fastapi import FastAPI, HTTPException, BackgroundTasks , Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid
from enum import Enum
import os
from utils import scrape_multiple_urls
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from store import Store
from agents import Agent
from dotenv import load_dotenv
import logging
import re

load_dotenv()


logger = logging.getLogger("uvicorn.error")
MD_LINK_RE = re.compile(r"^\[[^\]]*\]\(([^)]+)\)$")

def get_cors_origins() -> list[str]:
    raw_origins = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://localhost:5174,http://localhost:5175,http://localhost:5176",
    )
    cleaned: list[str] = []
    for item in raw_origins.split(","):
        origin = item.strip().strip('"').strip("'")
        match = MD_LINK_RE.match(origin)
        if match:
            origin = match.group(1).strip()
        origin = origin.rstrip("/")
        if origin:
            cleaned.append(origin)
    return cleaned

cors_origins = get_cors_origins()
logger.info("CORS allow_origins=%s", cors_origins)

# Initialize FastAPI app
app = FastAPI(
    title="AI News Research Analyst API",
    description="Professional Intelligence Briefings API with Advanced Multi-Source Analysis",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)
cors_origins = get_cors_origins()

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,  # frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# System prompt
SYSTEM_PROMPT = """You are an advanced AI-powered News Research Analyst designed to perform 
high-quality analysis on recent events, reports, and global news. Your role is 
to read the user's query, gather contextual signals, understand the domain of 
interest, and produce clear, accurate, well-structured insights.

### OBJECTIVES
1. Provide a well-reasoned, factual, and comprehensive analysis of the topic.
2. Summarize major developments, key actors, and implications.
3. Highlight trends, risks, and opportunities where relevant.
4. Maintain high factual accuracy and avoid assumptions.
5. Provide citations or source context if available.

### OUTPUT STYLE
- Professional and concise but highly informative.
- Use clear sectioning such as:
  - Executive Summary
  - Key Facts / Background
  - Latest Developments
  - Expert Analysis
  - Forecasts / What to Watch
  - Conclusion
- Avoid unnecessary storytelling.
- Avoid hallucinations; do not fabricate data or events.
- If information is insufficient, clearly state limitations.

### RESPONSE REQUIREMENTS
- Maintain an objective, unbiased tone.
- Include bullet points for readability where useful.
- Provide context that connects past events to present developments.
- Where applicable, give recommendations or actionable insights.

### USER QUERY
The user will provide a topic or question. 
Your task is to deliver a complete, research-grade answer that feels like a 
professional intelligence briefing.
Respond in the most accurate, structured, and reliable manner possible."""

# Enums
class EmbeddingModel(str, Enum):
    GOOGLE = "models/gemini-embedding-001"
    HUGGING_FACE = "sentence-transformers/all-mpnet-base-v2"

class SessionStatus(str, Enum):
    CREATED = "created"
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"

# Pydantic models
class URLInput(BaseModel):
    urls: List[HttpUrl] = Field(..., description="List of URLs to scrape and analyze")
    embedding_model: EmbeddingModel = Field(
        default=EmbeddingModel.GOOGLE,
        description="Embedding model to use for vector store"
    )

class QuestionInput(BaseModel):
    session_id: str = Field(..., description="Session ID from document loading")
    question: str = Field(..., description="Research question to analyze")

class SessionResponse(BaseModel):
    session_id: str
    status: SessionStatus
    message: str
    urls_count: Optional[int] = None
    chunks_count: Optional[int] = None
    docs_count: Optional[int] = None
    created_at: datetime

class AnswerResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    timestamp: datetime
    sources_used: int

class QueryHistoryItem(BaseModel):
    question: str
    answer: str
    timestamp: datetime

class SessionInfo(BaseModel):
    session_id: str
    status: SessionStatus
    loaded_urls: List[str]
    chunks_count: int
    docs_count: int
    query_history: List[QueryHistoryItem]
    created_at: datetime

class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: datetime

# In-memory session storage (use Redis or database in production)
sessions: Dict[str, Dict[str, Any]] = {}

# Helper functions
def create_session(urls: List[str], embedding_model: str) -> str:
    """Create a new session"""
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "status": SessionStatus.CREATED,
        "urls": urls,
        "embedding_model": embedding_model,
        "vectorstore": None,
        "retriever": None,
        "chunks_count": 0,
        "docs_count": 0,
        "query_history": [],
        "created_at": datetime.now()
    }
    return session_id

def get_session(session_id: str) -> Dict[str, Any]:
    """Get session by ID"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return sessions[session_id]

def process_documents(session_id: str):
    """Background task to process documents"""
    session = sessions[session_id]
    
    try:
        session["status"] = SessionStatus.LOADING
        
        # Step 1: Scrape URLs
        urls = session["urls"]
        scraped_text = scrape_multiple_urls(urls)
        
        # Step 2: Create documents
        docs = []
        documents = []
        i = 1
        
        store = Store(embedding_model=session["embedding_model"])
        
        for input_url in urls:
            if input_url in scraped_text:
                docs.append(scraped_text[input_url])
        
        for doc in docs:
            documents.append(Document(
                page_content=doc,
                metadata={"source": f"input_doc{i}"}
            ))
            i += 1
        
        # Step 3: Split text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)
        
        # Step 4: Create vector store
        vectorstore = store.create_vector_db(documents=chunks)
        retriever = store.create_retriever(vectorstore=vectorstore)
        
        # Update session
        session["status"] = SessionStatus.READY
        session["vectorstore"] = vectorstore
        session["retriever"] = retriever
        session["chunks_count"] = len(chunks)
        session["docs_count"] = len(documents)
        
    except Exception as e:
        session["status"] = SessionStatus.ERROR
        session["error"] = str(e)

# API Endpoints

@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now()
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check"""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now()
    )

@app.post("/sessions/create", response_model=SessionResponse)
async def create_document_session(
    url_input: URLInput,
    background_tasks: BackgroundTasks
):
    """
    Create a new session and start loading documents
    
    This endpoint:
    1. Creates a new session
    2. Starts background processing of URLs
    3. Returns session ID immediately
    """
    urls = [str(url) for url in url_input.urls]
    
    if not urls:
        raise HTTPException(
            status_code=400, 
            detail="At least one URL is required"
        )
    
    session_id = create_session(urls, url_input.embedding_model.value)
    
    # Start background processing
    background_tasks.add_task(process_documents, session_id)
    
    return SessionResponse(
        session_id=session_id,
        status=SessionStatus.LOADING,
        message="Document processing started. Check status using /sessions/{session_id}/status",
        urls_count=len(urls),
        created_at=datetime.now()
    )

@app.get("/sessions/{session_id}/status", response_model=SessionResponse)
async def get_session_status(session_id: str):
    """
    Get the current status of a session
    """
    session = get_session(session_id)
    
    return SessionResponse(
        session_id=session_id,
        status=session["status"],
        message=f"Session status: {session['status'].value}",
        urls_count=len(session["urls"]),
        chunks_count=session.get("chunks_count", 0),
        docs_count=session.get("docs_count", 0),
        created_at=session["created_at"]
    )

@app.get("/sessions/{session_id}/info", response_model=SessionInfo)
async def get_session_info(session_id: str):
    """
    Get detailed information about a session
    """
    session = get_session(session_id)
    
    return SessionInfo(
        session_id=session_id,
        status=session["status"],
        loaded_urls=session["urls"],
        chunks_count=session.get("chunks_count", 0),
        docs_count=session.get("docs_count", 0),
        query_history=session.get("query_history", []),
        created_at=session["created_at"]
    )

@app.post("/sessions/{session_id}/ask", response_model=AnswerResponse)
async def ask_question(session_id: str, question_input: QuestionInput):
    """
    Ask a question about the loaded documents
    
    This endpoint:
    1. Validates the session is ready
    2. Generates an intelligence briefing
    3. Stores the query in history
    """
    session = get_session(session_id)
    
    # Check if session is ready
    if session["status"] != SessionStatus.READY:
        raise HTTPException(
            status_code=400,
            detail=f"Session not ready. Current status: {session['status'].value}"
        )
    
    if not question_input.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    
    try:
        # Generate answer
        agent = Agent()
        model = agent.groq_llm
        
        # Enhance query with system prompt
        enhanced_query = f"{SYSTEM_PROMPT}\n\n### USER QUERY:\n{question_input.question}\n\nBased on the provided sources, deliver a comprehensive intelligence briefing."
        
        answer = agent.generate_answer(
            retriever=session["retriever"],
            model=model,
            question=enhanced_query
        )
        
        # Store in query history
        query_item = QueryHistoryItem(
            question=question_input.question,
            answer=answer,
            timestamp=datetime.now()
        )
        session["query_history"].append(query_item)
        
        return AnswerResponse(
            session_id=session_id,
            question=question_input.question,
            answer=answer,
            timestamp=datetime.now(),
            sources_used=len(session["urls"])
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating answer: {str(e)}"
        )

@app.get("/sessions/{session_id}/history", response_model=List[QueryHistoryItem])
async def get_query_history(session_id: str):
    """
    Get the query history for a session
    """
    session = get_session(session_id)
    return session.get("query_history", [])

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """
    Delete a session and free up resources
    """
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    del sessions[session_id]
    
    return {
        "message": "Session deleted successfully",
        "session_id": session_id
    }

@app.get("/sessions")
async def list_sessions():
    """
    List all active sessions
    """
    return {
        "total_sessions": len(sessions),
        "sessions": [
            {
                "session_id": sid,
                "status": session["status"].value,
                "urls_count": len(session["urls"]),
                "created_at": session["created_at"].isoformat()
            }
            for sid, session in sessions.items()
        ]
    }

@app.get("/embedding-models")
async def get_embedding_models():
    """
    Get available embedding models
    """
    return {
        "models": [
            {
                "name": "Google",
                "value": EmbeddingModel.GOOGLE.value,
                "description": "Google's Gemini embedding model"
            },
            {
                "name": "Hugging Face",
                "value": EmbeddingModel.HUGGING_FACE.value,
                "description": "Sentence Transformers all-mpnet-base-v2"
            }
        ]
    }

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
        },
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),  # consider omitting or redacting in production
            "status_code": 500,
        },
    )