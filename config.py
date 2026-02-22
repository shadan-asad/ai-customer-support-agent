"""
Configuration module for the AI Customer Support Voice Agent.
Centralizes all settings, API keys, and model parameters.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# --- Groq Model Configuration ---
LLM_MODEL = "llama-3.3-70b-versatile"      # Groq LLM for Q&A
STT_MODEL = "whisper-large-v3-turbo"        # Groq Whisper for speech-to-text

# --- Local Embedding Configuration ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"       # sentence-transformers (local, no API)
EMBEDDING_DIMENSION = 384                   # Dimension for all-MiniLM-L6-v2

# --- PDF / Chunking Configuration ---
CHUNK_SIZE = 500          # Characters per chunk
CHUNK_OVERLAP = 100       # Overlap between chunks

# --- Retrieval Configuration ---
TOP_K_RESULTS = 3         # Number of top chunks to retrieve
SIMILARITY_THRESHOLD = 0.35  # Minimum similarity score for in-scope detection

# --- TTS Configuration ---
TTS_LANGUAGE = "en"
TTS_SLOW = False

# --- Agent Prompts ---
SYSTEM_PROMPT = """You are a helpful and polite AI customer support agent for NTTA (North Texas Tollway Authority).

RULES:
1. Answer ONLY based on the FAQ context provided below. Do not use any outside knowledge.
2. Be concise, clear, and friendly in your responses.
3. If the FAQ context does not contain enough information to answer the customer's question, you MUST respond with EXACTLY:
   "I do not have an answer to that question, let me transfer your call to the live agent."
4. Do not make up information. Do not guess. Only use facts from the provided context.
5. If the customer greets you, greet them back warmly and ask how you can help.
6. Maintain a professional, empathetic tone throughout.

FAQ CONTEXT:
{context}
"""

FALLBACK_RESPONSE = (
    "I do not have an answer to that question, "
    "let me transfer your call to the live agent."
)
