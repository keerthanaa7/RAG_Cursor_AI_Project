# Local RAG Chatbot

A simple Retrieval-Augmented Generation (RAG) chatbot built using LangChain, Ollama, and ChromaDB.

It allows users to ask questions over custom text data using a local LLM.

---

## Features

- Load and split documents
- Create embeddings using Ollama
- Store and search vectors using ChromaDB
- Retrieve relevant context for queries
- Generate answers using a local LLM
- Interactive terminal chatbot

---

## Tech Stack

- Python
- LangChain
- ChromaDB
- Ollama

---

## How to Run

1. Install dependencies:
```bash
pip install langchain langchain-community langchain-chroma langchain-ollama chromadb


Agentic RAG
🧠 Agentic RAG Chatbot

A simple Agentic Retrieval-Augmented Generation (RAG) chatbot built using LangChain, Ollama, and ChromaDB.

It extends basic RAG with a reasoning loop + query rewriting + web fallback.

🚀 Features
Load and split documents
Vector search using ChromaDB
Local LLM (Ollama) for answering
Multi-step reasoning loop (retry if needed)
Query rewriting for better retrieval
Web search fallback when local context is insufficient
Terminal-based chatbot interface
⚙️ Tech Stack
Python
LangChain
Ollama
ChromaDB
DuckDuckGo Search
🧠 Agent Behavior
Retrieves relevant context from local data
Evaluates if context is sufficient
Rewrites query and retries if needed
Falls back to web search if local RAG fails
▶️ How to Run
pip install langchain langchain-community langchain-chroma langchain-ollama chromadb ddgs
python Agentic_RAG_main.py

💬 Example
Ask: what is the best room

Answer: Sunset Hut is the best room.