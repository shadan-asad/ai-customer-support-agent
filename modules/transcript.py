"""
Transcript Manager Module.
Maintains a running conversation transcript and provides formatting utilities.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class TranscriptEntry:
    """A single entry in the conversation transcript."""
    role: str           # "Customer" or "Agent"
    text: str           # The spoken/generated text
    timestamp: str      # ISO format timestamp

    def format(self) -> str:
        """Format the entry for display."""
        return f"[{self.timestamp}] {self.role}: {self.text}"


class TranscriptManager:
    """
    Manages the conversation transcript between the customer and the AI agent.
    """

    def __init__(self):
        self.entries: list[TranscriptEntry] = []
        self.call_started: str | None = None
        self.call_ended: str | None = None

    def start_call(self) -> None:
        """Mark the beginning of a call."""
        self.entries.clear()
        self.call_started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.call_ended = None
        logger.info(f"Call started at {self.call_started}")

    def end_call(self) -> None:
        """Mark the end of a call."""
        self.call_ended = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"Call ended at {self.call_ended}")

    def add_entry(self, role: str, text: str) -> TranscriptEntry:
        """
        Add an entry to the transcript.
        
        Args:
            role: The speaker — "Customer" or "Agent".
            text: The spoken or generated text.
        
        Returns:
            The created TranscriptEntry.
        """
        entry = TranscriptEntry(
            role=role,
            text=text,
            timestamp=datetime.now().strftime("%H:%M:%S"),
        )
        self.entries.append(entry)
        logger.info(f"Transcript entry added: [{entry.role}] {entry.text[:80]}...")
        return entry

    def get_full_transcript(self) -> str:
        """
        Get the complete formatted transcript.
        
        Returns:
            Multi-line formatted transcript string.
        """
        if not self.entries:
            return "No conversation recorded."

        lines = []
        lines.append(f"=== Call Transcript ===")
        if self.call_started:
            lines.append(f"Call Started: {self.call_started}")
        lines.append("")

        for entry in self.entries:
            lines.append(entry.format())

        lines.append("")
        if self.call_ended:
            lines.append(f"Call Ended: {self.call_ended}")
        lines.append(f"Total Exchanges: {len(self.entries)}")
        lines.append("=" * 24)

        return "\n".join(lines)

    def get_entries(self) -> list[TranscriptEntry]:
        """Get all transcript entries."""
        return self.entries.copy()

    @property
    def is_active(self) -> bool:
        """Check if a call is currently active."""
        return self.call_started is not None and self.call_ended is None

    @property
    def entry_count(self) -> int:
        """Get the number of transcript entries."""
        return len(self.entries)
