"""
AI Customer Support Voice Agent — Streamlit Application.

Entry point for the voice-based customer support agent.
Provides a Streamlit UI with audio recording, FAQ-based Q&A via Groq,
and full conversation transcript display.

Usage:
    streamlit run voice_agent.py
"""

import streamlit as st
import logging
import os
import base64
import time
import hashlib

from config import GROQ_API_KEY, FALLBACK_RESPONSE
from modules.pdf_parser import parse_pdf
from modules.knowledge_base import KnowledgeBase
from modules.agent import SupportAgent
from modules.stt import transcribe
from modules.tts import synthesize
from modules.transcript import TranscriptManager

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Customer Support Agent",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- Custom CSS ---
st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        max-width: 800px;
        padding-top: 2rem;
    }
    
    /* Header styling */
    .agent-header {
        text-align: center;
        padding: 1.5rem 0;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .agent-header h1 {
        color: #e0e0e0;
        font-size: 1.8rem;
        margin: 0;
    }
    .agent-header p {
        color: #a0a0b0;
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
    }
    
    /* Status indicator */
    .status-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.5rem 0;
    }
    .status-active {
        background: rgba(76, 175, 80, 0.2);
        color: #66bb6a;
        border: 1px solid rgba(76, 175, 80, 0.4);
    }
    .status-inactive {
        background: rgba(158, 158, 158, 0.2);
        color: #bdbdbd;
        border: 1px solid rgba(158, 158, 158, 0.3);
    }
    .status-transfer {
        background: rgba(255, 152, 0, 0.2);
        color: #ffa726;
        border: 1px solid rgba(255, 152, 0, 0.4);
        animation: pulse-transfer 2s ease-in-out infinite;
    }
    
    @keyframes pulse-transfer {
        0%, 100% { opacity: 0.7; }
        50% { opacity: 1; }
    }
    
    /* Chat messages */
    .chat-message {
        padding: 0.8rem 1rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        max-width: 85%;
        line-height: 1.5;
    }
    .customer-msg {
        background: rgba(33, 150, 243, 0.15);
        border: 1px solid rgba(33, 150, 243, 0.3);
        margin-left: auto;
        text-align: right;
        color: #90caf9;
    }
    .agent-msg {
        background: rgba(76, 175, 80, 0.12);
        border: 1px solid rgba(76, 175, 80, 0.3);
        color: #a5d6a7;
    }
    .timestamp {
        font-size: 0.7rem;
        color: #888;
        margin-top: 4px;
    }
    
    /* Transfer banner */
    .transfer-banner {
        text-align: center;
        padding: 1rem;
        background: rgba(255, 152, 0, 0.15);
        border: 1px solid rgba(255, 152, 0, 0.4);
        border-radius: 12px;
        margin: 1rem 0;
        color: #ffb74d;
        font-weight: 500;
    }
    
    /* Transcript box */
    .transcript-box {
        background: rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1.2rem;
        font-family: 'Courier New', monospace;
        font-size: 0.85rem;
        white-space: pre-wrap;
        color: #c0c0c0;
        max-height: 500px;
        overflow-y: auto;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Session State Initialization
# ──────────────────────────────────────────────
def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        "kb": None,                      # KnowledgeBase instance
        "agent": None,                   # SupportAgent instance
        "transcript": TranscriptManager(),
        "call_active": False,
        "pdf_loaded": False,
        "pdf_name": "",
        "messages": [],                  # Chat display messages
        "transfer_triggered": False,
        "processing": False,
        "last_audio_hash": None,         # Dedup: hash of last processed audio
        "pending_tts": None,             # TTS audio bytes to play after rerun
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ──────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────
def autoplay_audio(audio_bytes: bytes) -> None:
    """Auto-play audio in the browser using JavaScript AudioContext.
    
    Uses JavaScript to decode and play audio, which works more reliably
    than <audio autoplay> since the user has already interacted with the page.
    """
    b64 = base64.b64encode(audio_bytes).decode()
    audio_html = f"""
    <audio autoplay="true" style="display:none;">
        <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
    </audio>
    <script>
        (function() {{
            // Try to play using AudioContext for better browser support
            try {{
                const audioData = atob("{b64}");
                const arrayBuffer = new ArrayBuffer(audioData.length);
                const view = new Uint8Array(arrayBuffer);
                for (let i = 0; i < audioData.length; i++) {{
                    view[i] = audioData.charCodeAt(i);
                }}
                const audioContext = new (window.AudioContext || window.webkitAudioContext)();
                audioContext.decodeAudioData(arrayBuffer, function(buffer) {{
                    const source = audioContext.createBufferSource();
                    source.buffer = buffer;
                    source.connect(audioContext.destination);
                    source.start(0);
                }});
            }} catch(e) {{
                // Fallback: try the audio element
                const audioElements = document.querySelectorAll('audio');
                if (audioElements.length > 0) {{
                    audioElements[audioElements.length - 1].play().catch(function() {{}});
                }}
            }}
        }})();
    </script>
    """
    st.components.v1.html(audio_html, height=0)


def display_chat_message(role: str, text: str, timestamp: str = "") -> None:
    """Display a styled chat bubble."""
    css_class = "customer-msg" if role == "Customer" else "agent-msg"
    icon = "🧑" if role == "Customer" else "🤖"
    st.markdown(
        f"""<div class="chat-message {css_class}">
            <strong>{icon} {role}</strong><br>{text}
            <div class="timestamp">{timestamp}</div>
        </div>""",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown("""
<div class="agent-header">
    <h1>🤖 AI Customer Support Agent</h1>
    <p>Voice-powered FAQ assistant • Powered by Groq</p>
</div>
""", unsafe_allow_html=True)

# --- API Key Check ---
if not GROQ_API_KEY:
    st.warning(
        "⚠️ **Groq API Key not found.** Please set `GROQ_API_KEY` in your `.env` file.\n\n"
        "Create a `.env` file in the project root with:\n"
        "```\nGROQ_API_KEY=your_key_here\n```"
    )
    st.stop()


# ──────────────────────────────────────────────
# Sidebar: FAQ Document Upload
# ──────────────────────────────────────────────
with st.sidebar:
    st.header("📄 FAQ Document")
    
    uploaded_file = st.file_uploader(
        "Upload FAQ PDF",
        type=["pdf"],
        help="Upload the FAQ document the agent will use to answer questions.",
    )
    
    # Also allow using the default FAQ
    use_default = st.checkbox(
        "Use default NTTA FAQ",
        value=True,
        help="Use the included NTTA Vehicle Ban FAQ document.",
    )
    
    if use_default and not st.session_state.pdf_loaded:
        default_path = os.path.join(
            os.path.dirname(__file__), "source_faqs.pdf"
        )
        if os.path.exists(default_path):
            with st.spinner("📖 Parsing & indexing FAQ document..."):
                chunks = parse_pdf(default_path)
                kb = KnowledgeBase()
                kb.build_index(chunks)
                st.session_state.kb = kb
                st.session_state.agent = SupportAgent(kb)
                st.session_state.pdf_loaded = True
                st.session_state.pdf_name = "source_faqs.pdf"
            st.success(f"✅ Loaded: {st.session_state.pdf_name}")
            st.info(f"📊 {len(chunks)} chunks indexed")
        else:
            st.error("Default FAQ PDF not found.")
    
    elif uploaded_file and not st.session_state.pdf_loaded:
        # Save uploaded file temporarily
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        
        with st.spinner("📖 Parsing & indexing FAQ document..."):
            chunks = parse_pdf(tmp_path)
            kb = KnowledgeBase()
            kb.build_index(chunks)
            st.session_state.kb = kb
            st.session_state.agent = SupportAgent(kb)
            st.session_state.pdf_loaded = True
            st.session_state.pdf_name = uploaded_file.name
        
        os.unlink(tmp_path)
        st.success(f"✅ Loaded: {st.session_state.pdf_name}")
        st.info(f"📊 {len(chunks)} chunks indexed")
    
    if st.session_state.pdf_loaded:
        st.divider()
        st.markdown(f"**Active FAQ:** {st.session_state.pdf_name}")
        
        if st.button("🔄 Reset FAQ", use_container_width=True):
            st.session_state.pdf_loaded = False
            st.session_state.kb = None
            st.session_state.agent = None
            st.rerun()


# ──────────────────────────────────────────────
# Main Content: Call Interface
# ──────────────────────────────────────────────
if not st.session_state.pdf_loaded:
    st.info("👈 Please load an FAQ document from the sidebar to get started.")
    st.stop()


# --- Call Controls ---
col1, col2 = st.columns(2)

with col1:
    if not st.session_state.call_active:
        if st.button("📞 Start Call", use_container_width=True, type="primary"):
            st.session_state.call_active = True
            st.session_state.messages.clear()
            st.session_state.transfer_triggered = False
            st.session_state.transcript.start_call()
            st.session_state.agent.reset()
            st.rerun()
    else:
        st.markdown(
            '<span class="status-badge status-active">🟢 Call Active</span>',
            unsafe_allow_html=True,
        )

with col2:
    if st.session_state.call_active:
        if st.button("📵 End Call", use_container_width=True, type="secondary"):
            st.session_state.call_active = False
            st.session_state.transcript.end_call()
            st.rerun()
    else:
        if st.session_state.transcript.entry_count > 0:
            st.markdown(
                '<span class="status-badge status-inactive">⚪ Call Ended</span>',
                unsafe_allow_html=True,
            )

st.divider()


# ──────────────────────────────────────────────
# Active Call: Chat Display + Input (bottom)
# ──────────────────────────────────────────────
if st.session_state.call_active:

    # --- Display Chat Messages FIRST (scrollable) ---
    st.subheader("💬 Conversation")

    if not st.session_state.messages:
        st.caption("Start speaking or typing to begin the conversation...")

    # Scrollable chat container
    chat_container = st.container(height=400)
    with chat_container:
        for msg in st.session_state.messages:
            display_chat_message(msg["role"], msg["text"], msg.get("timestamp", ""))
            if msg["role"] == "Agent" and "confidence" in msg:
                st.caption(f"   📊 Confidence: {msg['confidence']:.2f}")

        # Transfer banner
        if st.session_state.transfer_triggered:
            st.markdown(
                """<div class="transfer-banner">
                    🔄 Transferring to live agent... Please hold.
                </div>""",
                unsafe_allow_html=True,
            )

    # --- Play pending TTS audio (after rerun) ---
    if st.session_state.pending_tts:
        autoplay_audio(st.session_state.pending_tts)
        st.session_state.pending_tts = None

    st.divider()

    # --- Input Area at BOTTOM ---
    input_mode = st.radio(
        "Input Mode",
        ["🎤 Voice", "⌨️ Text"],
        horizontal=True,
        help="Choose voice recording or text chat input.",
    )

    if input_mode == "🎤 Voice":
        try:
            from audio_recorder_streamlit import audio_recorder
            audio_bytes = audio_recorder(
                text="Click to record your message",
                recording_color="#e53935",
                neutral_color="#90caf9",
                icon_size="2x",
                pause_threshold=2.0,
            )
        except ImportError:
            st.warning(
                "⚠️ `audio_recorder_streamlit` not installed. "
                "Using text mode instead. Install with: "
                "`pip install audio-recorder-streamlit`"
            )
            audio_bytes = None
            input_mode = "⌨️ Text"

        if audio_bytes and not st.session_state.processing:
            # Dedup: skip if this is the same audio we already processed
            audio_hash = hashlib.md5(audio_bytes).hexdigest()
            if audio_hash == st.session_state.last_audio_hash:
                pass  # Same audio, skip
            else:
                st.session_state.last_audio_hash = audio_hash
                st.session_state.processing = True

        if audio_bytes and st.session_state.processing:
            with st.spinner("🎧 Transcribing your speech..."):
                try:
                    customer_text = transcribe(audio_bytes, mime_type="audio/wav")
                    if customer_text and customer_text != "[inaudible]":
                        st.session_state.transcript.add_entry("Customer", customer_text)
                        st.session_state.messages.append({
                            "role": "Customer",
                            "text": customer_text,
                            "timestamp": st.session_state.transcript.entries[-1].timestamp,
                        })
                    else:
                        st.warning("Could not understand the audio. Please try again.")
                        st.session_state.processing = False
                        st.stop()
                except Exception as e:
                    st.error(f"Transcription error: {e}")
                    st.session_state.processing = False
                    st.stop()

            with st.spinner("🤔 Thinking..."):
                result = st.session_state.agent.answer(customer_text)
                agent_response = result["response"]

                st.session_state.transcript.add_entry("Agent", agent_response)
                st.session_state.messages.append({
                    "role": "Agent",
                    "text": agent_response,
                    "timestamp": st.session_state.transcript.entries[-1].timestamp,
                    "confidence": result["confidence"],
                })

                if result["transfer"]:
                    st.session_state.transfer_triggered = True

            with st.spinner("🔊 Generating speech..."):
                try:
                    tts_audio = synthesize(agent_response)
                    st.session_state.pending_tts = tts_audio
                except Exception as e:
                    st.warning(f"TTS error (text response still available): {e}")

            st.session_state.processing = False
            st.rerun()

    if input_mode == "⌨️ Text":
        with st.form("text_input_form", clear_on_submit=True):
            user_text = st.text_input(
                "Type your message:",
                placeholder="e.g. How do I reset my password?",
            )
            submitted = st.form_submit_button(
                "Send 📤", use_container_width=True, type="primary"
            )

        if submitted and user_text.strip():
            customer_text = user_text.strip()

            # Add customer message
            st.session_state.transcript.add_entry("Customer", customer_text)
            st.session_state.messages.append({
                "role": "Customer",
                "text": customer_text,
                "timestamp": st.session_state.transcript.entries[-1].timestamp,
            })

            with st.spinner("🤔 Thinking..."):
                result = st.session_state.agent.answer(customer_text)
                agent_response = result["response"]

                st.session_state.transcript.add_entry("Agent", agent_response)
                st.session_state.messages.append({
                    "role": "Agent",
                    "text": agent_response,
                    "timestamp": st.session_state.transcript.entries[-1].timestamp,
                    "confidence": result["confidence"],
                })

                if result["transfer"]:
                    st.session_state.transfer_triggered = True

            # Generate TTS audio and store for playback after rerun
            with st.spinner("🔊 Generating speech..."):
                try:
                    tts_audio = synthesize(agent_response)
                    st.session_state.pending_tts = tts_audio
                except Exception as e:
                    st.warning(f"TTS error (text response still available): {e}")

            st.rerun()


# ──────────────────────────────────────────────
# Post-Call: Full Transcript
# ──────────────────────────────────────────────
if (
    not st.session_state.call_active
    and st.session_state.transcript.entry_count > 0
):
    st.subheader("📝 Full Call Transcript")
    
    transcript_text = st.session_state.transcript.get_full_transcript()
    st.markdown(
        f'<div class="transcript-box">{transcript_text}</div>',
        unsafe_allow_html=True,
    )
    
    # Download button
    st.download_button(
        label="⬇️ Download Transcript",
        data=transcript_text,
        file_name="call_transcript.txt",
        mime="text/plain",
        use_container_width=True,
    )
    
    # Show conversation replay
    st.subheader("💬 Conversation Replay")
    for msg in st.session_state.messages:
        display_chat_message(msg["role"], msg["text"], msg.get("timestamp", ""))

    if st.button("🔄 Start New Call", use_container_width=True, type="primary"):
        st.session_state.messages.clear()
        st.session_state.transfer_triggered = False
        st.session_state.transcript = TranscriptManager()
        st.rerun()
