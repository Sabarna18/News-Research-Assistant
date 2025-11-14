# 📰 AI News Researcher Tool

An intelligent, automated **AI-powered news research assistant** that takes **multiple URLs**, scrapes the content, and allows users to **query the extracted information** using an advanced LLM-based RAG pipeline.

---

## 🚀 Features

- **Multi-URL Input**  
  Input any number of news article URLs.

- **Automated Web Scraping**  
  Scrapes article text using Selenium / undetected-chromedriver or BeautifulSoup.

- **Data Cleaning & Processing**  
  Removes distractions like ads, boilerplate, and HTML noise.

- **AI Q&A Engine**  
  Ask questions on *all* scraped content combined.

- **Embeddings + Vector Search**  
  Uses embeddings to retrieve the most relevant information efficiently.

- **Optional Streamlit UI**  
  Clean and simple interface for entering URLs and asking questions.

---

## 🧰 Tech Stack

- Python 3.x  
- Selenium / undetected-chromedriver  
- BeautifulSoup / lxml  
- LangChain (Document, Retriever, Embeddings, LLMs)  
- FAISS / ChromaDB  
- OpenAI / Gemini / Groq LLM APIs  
- Streamlit (optional)

---

## 📦 Project Structure

news-researcher/
│
├── main.py # Main Streamlit or CLI application
├── scraper.py # Handles URL scraping and extraction
├── processor.py # Text cleaning and normalization
├── embeddings.py # Embedding + vector DB builder
├── qa_engine.py # Retrieval-Augmented Q&A
├── requirements.txt
└── README.md

yaml
Copy code

---

## 🔧 Installation

```bash
git clone https://github.com/yourusername/news-researcher-tool.git
cd news-researcher-tool
pip install -r requirements.txt