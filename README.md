# AI-Powered Customer Support Voice Agent

An AI-powered customer support agent that handles voice calls, answers questions from a FAQ PDF document using RAG (Retrieval-Augmented Generation), and gracefully handles out-of-scope questions with live agent transfer — built with **Streamlit**, **Groq**, and **FAISS**.

## Features

- 🎤 **Voice & Text Input** — Record voice messages or type questions
- 🤖 **AI-Powered Answers** — Llama 3.3 70B (via Groq) with RAG for accurate, grounded responses
- 📄 **FAQ-Based Retrieval** — FAISS vector index with local sentence-transformer embeddings for semantic search
- 🔄 **Live Agent Transfer** — Automatic detection and handoff for out-of-scope questions
- 🔊 **Text-to-Speech** — Agent responses are spoken aloud via gTTS
- 📝 **Full Transcript** — Complete conversation log displayed and downloadable after call
- 📊 **Confidence Scoring** — Similarity scores shown for each response

## Architecture

```
Customer Audio → Groq Whisper STT → RAG (FAISS) → Groq LLM → gTTS → Audio Playback
                                                                  ↓
                                                          Transcript Manager
```

| Component | Technology |
|-----------|------------|
| LLM | Llama 3.3 70B Versatile (Groq) |
| Embeddings | all-MiniLM-L6-v2 (local, sentence-transformers) |
| Vector Store | FAISS (in-memory) |
| STT | Whisper Large V3 Turbo (Groq) |
| TTS | gTTS (Google Text-to-Speech) |
| PDF Parsing | PyMuPDF |
| Frontend | Streamlit |

## Setup Instructions

### 1. Prerequisites

- Python 3.11+
- A Groq API Key ([Get one free here](https://console.groq.com/keys))

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Key

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:

```
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### 4. Run the Application

```bash
streamlit run voice_agent.py
```

The app will open at `http://localhost:8501`.

### 5. Using Docker (Optional)

```bash
docker build -t ai-support-agent .
docker run -p 8501:8501 --env-file .env ai-support-agent
```

## Usage

1. **Load FAQ** — The NTTA Vehicle Ban FAQ is loaded by default, or upload your own PDF from the sidebar
2. **Start Call** — Click "📞 Start Call" to begin a session
3. **Ask Questions** — Use voice recording 🎤 or text input ⌨️
4. **Listen to Responses** — Agent answers are spoken aloud and displayed as chat
5. **End Call** — Click "📵 End Call" to see the full transcript
6. **Download** — Save the transcript as a text file

## Call Flow Example

```
Customer: "How do I settle my bill?"
Agent:    "You can settle your bill by logging into your online account
           or calling 972-818-6882 or 817-731-6882. You can pay with
           cash, money order, or credit card..."

Customer: "Do you support cryptocurrency payments?"
Agent:    "I do not have an answer to that question, let me transfer
           your call to the live agent."
           [🔄 Transfer indicator appears]
```

## Project Structure

```
ai-customer-support-agent/
├── voice_agent.py              # Streamlit app entry point
├── config.py                   # Configuration & API keys
├── requirements.txt            # Dependencies
├── Dockerfile                  # Docker containerization
├── .env.example                # Environment template
├── NTTA VEHICLE BAN FAQs.pdf   # Default FAQ document
├── modules/
│   ├── __init__.py
│   ├── pdf_parser.py           # PDF ingestion & chunking
│   ├── knowledge_base.py       # FAISS index & retrieval (sentence-transformers)
│   ├── stt.py                  # Speech-to-Text (Groq Whisper)
│   ├── tts.py                  # Text-to-Speech (gTTS)
│   ├── agent.py                # Core QA agent (Groq LLM + RAG)
│   └── transcript.py           # Conversation transcript manager
└── README.md
```

## Design Decisions

1. **Groq for LLM & STT** — Ultra-fast inference with Llama 3.3 70B for Q&A and Whisper Large V3 Turbo for speech transcription
2. **Local Embeddings** — sentence-transformers (all-MiniLM-L6-v2) runs locally, eliminating API dependency for embeddings
3. **gTTS for TTS** — Free, no API key needed, good quality for English
4. **FAISS for retrieval** — Lightweight in-memory vector store, perfect for single-document FAQ
5. **Double-gate out-of-scope detection** — Both similarity threshold AND LLM instruction following ensure the agent never hallucinates answers
6. **Audio deduplication** — MD5 hash check prevents the same recording from being processed multiple times on Streamlit reruns
7. **Push-to-talk pattern** — Practical for demo purposes; records discrete audio clips rather than continuous streaming
8. **Text input fallback** — Allows testing the full pipeline without a microphone

## Configuration

Key parameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 500 | Characters per FAQ chunk |
| `CHUNK_OVERLAP` | 100 | Overlap between chunks |
| `TOP_K_RESULTS` | 3 | Chunks retrieved per query |
| `SIMILARITY_THRESHOLD` | 0.35 | Min score for in-scope detection |
| `LLM_MODEL` | llama-3.3-70b-versatile | Groq LLM model |
| `STT_MODEL` | whisper-large-v3-turbo | Groq Whisper model |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Local embedding model |
