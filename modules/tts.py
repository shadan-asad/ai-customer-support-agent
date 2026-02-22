"""
Text-to-Speech Module.
Converts agent text responses to spoken audio using gTTS.
"""

import io
import logging

from gtts import gTTS

from config import TTS_LANGUAGE, TTS_SLOW

logger = logging.getLogger(__name__)


def synthesize(text: str, language: str = TTS_LANGUAGE, slow: bool = TTS_SLOW) -> bytes:
    """
    Convert text to speech audio bytes using Google Text-to-Speech (gTTS).
    
    Args:
        text: The text to synthesize into speech.
        language: Language code (default: "en").
        slow: If True, speak slowly.
    
    Returns:
        Audio bytes in MP3 format.
    
    Raises:
        ValueError: If text is empty.
        RuntimeError: If TTS synthesis fails.
    """
    if not text or not text.strip():
        raise ValueError("Empty text provided for speech synthesis.")

    try:
        tts = gTTS(text=text, lang=language, slow=slow)
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        audio_bytes = audio_buffer.read()
        
        logger.info(
            f"Synthesized {len(audio_bytes)} bytes of audio "
            f"for text: '{text[:60]}...'"
        )
        return audio_bytes

    except Exception as e:
        logger.error(f"TTS synthesis failed: {e}")
        raise RuntimeError(f"Failed to synthesize speech: {e}") from e
