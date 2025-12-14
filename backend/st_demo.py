import streamlit as st
from utils import scrape_multiple_urls
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from store import Store
from agents import Agent

# Page configuration
st.set_page_config(
    page_title="AI News Researcher",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Advanced AI Research Analyst System Prompt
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

# Custom CSS for professional styling
st.markdown("""
    <style>
    /* Main container styling */
    .main {
        padding: 2rem;
    }
    
    /* Header styling */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 3rem 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .main-title {
        color: white;
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-align: center;
    }
    
    .subtitle {
        color: rgba(255,255,255,0.9);
        font-size: 1.2rem;
        text-align: center;
        margin-top: 0.5rem;
    }
    
    /* Input section styling */
    .input-section {
        background: gray;
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
    }
    
    .section-header {
        color: #667eea;
        font-size: 1.5rem;
        font-weight: 600;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
    }
    
    .section-icon {
        margin-right: 0.5rem;
    }
    
    /* Button styling */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    /* Results container */
    .results-container {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-top: 2rem;
        color: #e0e0e0;
    }
    
    .info-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-left: 4px solid #2196f3;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    
    .intelligence-briefing {
        background: #2d2d44;
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
        line-height: 1.8;
        color: #f5f5f5;
    }
    
    .briefing-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
        font-weight: 600;
        font-size: 1.3rem;
    }
    
    /* Streamlit specific overrides */
    div[data-testid="stTextInput"] > div > div {
        background-color: #f8f9fa;
    }
    
    .stTextInput input {
        border-radius: 8px;
        color: #1f1f1f !important;
        font-weight: 500;
    }
    
    .stTextInput input::placeholder {
        color: #999 !important;
    }
    
    /* Analysis badge */
    .analysis-badge {
        display: inline-block;
        background: #4caf50;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    .status-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 600;
        margin: 0.5rem 0;
    }
    
    .badge-loaded {
        background: #4caf50;
        color: white;
    }
    
    .badge-ready {
        background: #2196f3;
        color: white;
    }
    
    .badge-empty {
        background: #ff9800;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state for document storage
if "input_count" not in st.session_state:
    st.session_state.input_count = 1
if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "loaded_urls" not in st.session_state:
    st.session_state.loaded_urls = []
if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0
if "docs_count" not in st.session_state:
    st.session_state.docs_count = 0
if "query_history" not in st.session_state:
    st.session_state.query_history = []

# Header section
st.markdown("""
    <div class="header-container">
        <h1 class="main-title">🔍 AI-Powered News Research Analyst</h1>
        <p class="subtitle">Professional Intelligence Briefings • Advanced Multi-Source Analysis • Expert-Grade Insights</p>
    </div>
""", unsafe_allow_html=True)

# Main content layout
col1, col2 = st.columns([2, 1])

with col1:
    # URL Input Section
    st.markdown('<div class="input-section">', unsafe_allow_html=True)
    st.markdown('<h3 class="section-header"><span class="section-icon">🌐</span>News Source URLs</h3>', unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
            <strong>ℹ️ Instructions:</strong> Add URLs from news articles, reports, or documents you want to analyze. 
            Click "Load Documents" once to process all sources. You can then ask multiple questions without reloading.
        </div>
    """, unsafe_allow_html=True)
    
    # Buttons for adding and removing fields
    col_add, col_remove = st.columns(2)
    with col_add:
        if st.button("➕ Add URL Field", use_container_width=True):
            st.session_state.input_count += 1
            st.rerun()
    with col_remove:
        if st.button("➖ Remove Last Field", use_container_width=True, disabled=(st.session_state.input_count <= 1)):
            if st.session_state.input_count > 1:
                st.session_state.input_count -= 1
                st.rerun()
    
    st.markdown("---")
    options = {"Google" : "models/gemini-embedding-001",
           "Hugging_face" : "sentence-transformers/all-mpnet-base-v2"}

    option = st.selectbox("Select embeddings" , list(options.keys()))
    embedding_model = options[option]
    
    
    # Render text inputs dynamically
    inputs = []
    for i in range(st.session_state.input_count):
        text = st.text_input(
            f"URL {i+1}", 
            key=f"url_input_{i}",
            placeholder=f"https://example.com/news-article-{i+1}"
        )
        inputs.append(text)
    
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    # Info panel
    st.markdown('<div class="input-section">', unsafe_allow_html=True)
    st.markdown('<h3 class="section-header"><span class="section-icon">📊</span>System Status</h3>', unsafe_allow_html=True)
    
    # Display document loading status
    if st.session_state.documents_loaded:
        st.markdown('<div class="status-badge badge-loaded">✅ Documents Loaded</div>', unsafe_allow_html=True)
        st.metric("Sources Loaded", len(st.session_state.loaded_urls))
        st.metric("Text Chunks", st.session_state.chunks_count)
        st.metric("Questions Asked", len(st.session_state.query_history))
    else:
        st.markdown('<div class="status-badge badge-empty">⚠️ No Documents Loaded</div>', unsafe_allow_html=True)
        st.metric("URL Sources Added", st.session_state.input_count)
        st.metric("Active URLs", len([url for url in inputs if url.strip()]))
    
    st.markdown("---")
    st.markdown("**🤖 AI Model:** Advanced Research Analyst")
    st.markdown("**📚 Method:** RAG + Multi-Source Synthesis")
    st.markdown("**🔍 Output:** Intelligence Briefing Format")
    st.markdown("**✅ Quality:** Expert-Grade Analysis")
    
    # Reset button if documents are loaded
    if st.session_state.documents_loaded:
        st.markdown("---")
        if st.button("🔄 Reset & Load New Documents", use_container_width=True, type="secondary"):
            st.session_state.documents_loaded = False
            st.session_state.vectorstore = None
            st.session_state.retriever = None
            st.session_state.loaded_urls = []
            st.session_state.chunks_count = 0
            st.session_state.docs_count = 0
            st.session_state.query_history = []
            st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)

# Load Documents Section (only show if not loaded)
if not st.session_state.documents_loaded:
    st.markdown('<div class="input-section">', unsafe_allow_html=True)
    st.markdown('<h3 class="section-header"><span class="section-icon">📥</span>Load Documents</h3>', unsafe_allow_html=True)
    
    col_load1, col_load2, col_load3 = st.columns([1, 2, 1])
    with col_load2:
        if st.button("📚 Load & Process Documents", use_container_width=True, type="primary"):
            if not any([url.strip() for url in inputs]):
                st.error("⚠️ Please provide at least one URL before loading documents.")
            else:
                with st.spinner("🔄 Loading and processing documents..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    try:
                        # Step 1: Scraping
                        status_text.text("📡 Gathering intelligence from sources (Scraping Web)...")
                        progress_bar.progress(20)
                        valid_urls = [url for url in inputs if url.strip()]
                        scraped_text = scrape_multiple_urls(valid_urls)
                        
                        # Step 2: Document preparation
                        status_text.text("📄 Processing and indexing documents (Creating Documents)...")
                        progress_bar.progress(40)
                        docs = []
                        documents = []
                        i = 1
                        store = Store(embedding_model=embedding_model)
                        
                        for input_url in valid_urls:
                            if input_url in scraped_text:
                                docs.append(scraped_text[input_url])
                        
                        for doc in docs:
                            documents.append(Document(
                                page_content=doc,
                                metadata={"source": f"input_doc{i}"}
                            ))
                            i = i + 1
                        
                        # Step 3: Text splitting
                        status_text.text("✂️ Chunking content for optimal retrieval (splitting texts)...")
                        progress_bar.progress(60)
                        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                        chunks = text_splitter.split_documents(documents)
                        
                        # Step 4: Vector store creation
                        status_text.text("🗄️ Building knowledge base (creating Vector Store and Embedding)...")
                        progress_bar.progress(80)
                        vectorstore = store.create_vector_db(documents=chunks)
                        retriever = store.create_retriever(vectorstore=vectorstore)
                        
                        progress_bar.progress(100)
                        status_text.text("✅ Documents loaded successfully!")
                        
                        # Store in session state
                        st.session_state.documents_loaded = True
                        st.session_state.vectorstore = vectorstore
                        st.session_state.retriever = retriever
                        st.session_state.loaded_urls = valid_urls
                        st.session_state.chunks_count = len(chunks)
                        st.session_state.docs_count = len(documents)
                        
                        st.success("✅ Documents loaded and ready for analysis! You can now ask multiple questions.")
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"❌ Error loading documents: {str(e)}")
                        progress_bar.empty()
                        status_text.empty()
    
    st.markdown('</div>', unsafe_allow_html=True)

# Question Input Section (only show if documents are loaded)
if st.session_state.documents_loaded:
    st.markdown('<div class="input-section">', unsafe_allow_html=True)
    st.markdown('<h3 class="section-header"><span class="section-icon">❓</span>Ask Questions</h3>', unsafe_allow_html=True)
    
    st.markdown('<div class="status-badge badge-ready">🎯 Ready for Analysis</div>', unsafe_allow_html=True)
    
    question = st.text_input(
        "What intelligence briefing would you like?", 
        placeholder="e.g., Analyze the latest developments in AI regulation and their impact on the tech industry",
        key="question_input"
    )
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
    with col_btn2:
        ask_button = st.button("🚀 Generate Intelligence Briefing", use_container_width=True, type="primary")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Process question
    if ask_button:
        if not question.strip():
            st.error("⚠️ Please enter a research query.")
        else:
            with st.spinner("🤖 Generating intelligence briefing..."):
                try:
                    agent = Agent()
                    model = agent.groq_llm
                    
                    # Enhance the question with the system prompt
                    enhanced_query = f"{SYSTEM_PROMPT}\n\n### USER QUERY:\n{question}\n\nBased on the provided sources, deliver a comprehensive intelligence briefing."
                    
                    answer = agent.generate_answer(
                        retriever=st.session_state.retriever, 
                        model=model, 
                        question=enhanced_query
                    )
                    
                    # Add to query history
                    st.session_state.query_history.append({
                        "question": question,
                        "answer": answer
                    })
                    
                    # Display results in intelligence briefing format
                    st.markdown('<div class="results-container">', unsafe_allow_html=True)
                    
                    st.markdown('<div class="analysis-badge">📋 INTELLIGENCE BRIEFING</div>', unsafe_allow_html=True)
                    
                    st.markdown('<div class="briefing-header">🎯 Research Query</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="intelligence-briefing">{question}</div>', unsafe_allow_html=True)
                    
                    st.markdown("---")
                    
                    st.markdown('<div class="briefing-header">📊 Analysis & Findings</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="intelligence-briefing">{answer}</div>', unsafe_allow_html=True)
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"❌ Error generating briefing: {str(e)}")

# Query History Section
if st.session_state.query_history:
    st.markdown("---")
    st.markdown('<div class="input-section">', unsafe_allow_html=True)
    st.markdown('<h3 class="section-header"><span class="section-icon">📜</span>Query History</h3>', unsafe_allow_html=True)
    
    with st.expander(f"View Previous Queries ({len(st.session_state.query_history)} total)", expanded=False):
        for idx, query in enumerate(reversed(st.session_state.query_history), 1):
            st.markdown(f"**Query {len(st.session_state.query_history) - idx + 1}:** {query['question']}")
            with st.container():
                st.markdown(f'<div class="intelligence-briefing" style="margin-top: 0.5rem; margin-bottom: 1.5rem;">{query["answer"]}</div>', unsafe_allow_html=True)
            st.markdown("---")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Source Attribution (if documents are loaded)
if st.session_state.documents_loaded:
    with st.expander("📎 Source Attribution & Processing Metadata"):
        col_meta1, col_meta2, col_meta3 = st.columns(3)
        
        with col_meta1:
            st.metric("Sources Analyzed", len(st.session_state.loaded_urls))
        
        with col_meta2:
            st.metric("Text Chunks", st.session_state.chunks_count)
        
        with col_meta3:
            st.metric("Documents Processed", st.session_state.docs_count)
        
        st.markdown("---")
        st.markdown("**📰 Source URLs:**")
        for idx, url in enumerate(st.session_state.loaded_urls, 1):
            st.markdown(f"`{idx}.` [{url}]({url})")
        
        st.markdown("---")
        st.markdown("**⚙️ Processing Configuration:**")
        st.code(f"""
Chunk Size: 1000 characters
Chunk Overlap: 200 characters
Total Chunks: {st.session_state.chunks_count}
Retrieval Method: Vector Similarity Search
AI Model: Groq LLM (Advanced Research Analyst)
Output Format: Professional Intelligence Briefing
        """)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem 0;">
        <p><strong>AI-Powered News Research Analyst</strong> | Built with Advanced RAG Architecture<br>
        <a href="#" style="color: #667eea; text-decoration: none;">Documentation</a> | 
        <a href="#" style="color: #667eea; text-decoration: none;">API Reference</a> | 
        <a href="#" style="color: #667eea; text-decoration: none;">Support</a></p>
    </div>
""", unsafe_allow_html=True)