"""
Speech-to-Text Module.
Transcribes customer audio using Groq's Whisper API.
"""

import io
import logging
import tempfile
import os
from typing import Optional

from groq import Groq

from config import GROQ_API_KEY, STT_MODEL

logger = logging.getLogger(__name__)

_client: Optional[Groq] = None


def _get_client() -> Groq:
    """Get the Groq client, created lazily."""
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def transcribe(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
    """
    Transcribe audio to text using Groq's Whisper API.

    Args:
        audio_bytes: Raw audio data bytes.
        mime_type: MIME type of the audio (e.g., "audio/wav", "audio/webm").

    Returns:
        Transcribed text string.

    Raises:
        ValueError: If audio_bytes is empty.
        RuntimeError: If transcription fails.
    """
    if not audio_bytes:
        raise ValueError("Empty audio input provided.")

    tmp_path = None
    try:
        client = _get_client()

        # Determine file extension from mime type
        ext_map = {
            "audio/wav": ".wav",
            "audio/webm": ".webm",
            "audio/mp3": ".mp3",
            "audio/mpeg": ".mp3",
            "audio/ogg": ".ogg",
            "audio/flac": ".flac",
        }
        suffix = ext_map.get(mime_type, ".wav")

        # Save audio to a temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        # Transcribe using Groq Whisper API
        with open(tmp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model=STT_MODEL,
                file=audio_file,
                language="en",
                response_format="text",
            )

        # Clean up temp file
        os.unlink(tmp_path)

        result = transcription.strip() if isinstance(transcription, str) else transcription.text.strip()
        logger.info(f"Transcription result: '{result[:100]}...'")
        return result

    except Exception as e:
        logger.error(f"STT transcription failed: {e}")
        # Clean up temp file on error
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise RuntimeError(f"Failed to transcribe audio: {e}") from e
