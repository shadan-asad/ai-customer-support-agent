"""
Core Agent Module.
Orchestrates the question-answering flow using Groq LLM with RAG.
Handles in-scope FAQ answers and out-of-scope fallback with live agent transfer.
"""

import logging
from typing import Optional

from groq import Groq

from config import GROQ_API_KEY, LLM_MODEL, SYSTEM_PROMPT, FALLBACK_RESPONSE
from modules.knowledge_base import KnowledgeBase

logger = logging.getLogger(__name__)

_client: Optional[Groq] = None


def _get_client() -> Groq:
    """Get the Groq client, created lazily."""
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


class SupportAgent:
    """
    AI Customer Support Agent powered by Groq with RAG.

    Uses the knowledge base to retrieve relevant FAQ context,
    then generates grounded responses via Groq (Llama 3.3).
    Triggers live agent transfer for out-of-scope questions.
    """

    def __init__(self, knowledge_base: KnowledgeBase):
        self.kb = knowledge_base
        self.conversation_history: list[dict] = []

    def _build_messages(self, context: str, question: str) -> list[dict]:
        """Build the chat messages with system prompt and conversation history."""
        system_msg = SYSTEM_PROMPT.format(context=context)

        messages = [{"role": "system", "content": system_msg}]

        # Add recent conversation history for context continuity
        if self.conversation_history:
            recent = self.conversation_history[-6:]  # Last 3 exchanges
            for entry in recent:
                role = "user" if entry["role"] == "Customer" else "assistant"
                messages.append({"role": role, "content": entry["text"]})

        messages.append({"role": "user", "content": question})
        return messages

    def answer(self, question: str) -> dict:
        """
        Generate an answer to a customer question.

        Args:
            question: The customer's question (transcribed text).

        Returns:
            Dict with:
                - 'response': The agent's text response.
                - 'transfer': True if the call should be transferred.
                - 'confidence': Similarity score of the best match.
                - 'sources': List of source chunk texts used.
        """
        if not self.kb.is_ready:
            return {
                "response": "I'm sorry, the FAQ system is not ready yet. Please try again.",
                "transfer": False,
                "confidence": 0.0,
                "sources": [],
            }

        # Retrieve relevant context from the knowledge base
        context, has_relevant = self.kb.get_relevant_context(question)

        # Get search results for confidence scoring
        search_results = self.kb.search(question)
        best_score = search_results[0]["score"] if search_results else 0.0
        sources = [r["chunk"].text for r in search_results if r["is_relevant"]]

        # Handle greetings and simple exchanges directly
        greeting_words = {
            "hi", "hello", "hey", "good morning", "good afternoon",
            "good evening", "howdy", "greetings",
        }
        if question.strip().lower().rstrip("!.,") in greeting_words:
            response = (
                "Hello! Welcome to NTTA Customer Support. "
                "How can I help you today?"
            )
            self._add_to_history("Customer", question)
            self._add_to_history("Agent", response)
            return {
                "response": response,
                "transfer": False,
                "confidence": 1.0,
                "sources": [],
            }

        if not has_relevant:
            # Out-of-scope: No relevant FAQ found
            logger.info(
                f"Out-of-scope question detected (best score: {best_score:.3f}): "
                f"'{question[:80]}...'"
            )
            self._add_to_history("Customer", question)
            self._add_to_history("Agent", FALLBACK_RESPONSE)
            return {
                "response": FALLBACK_RESPONSE,
                "transfer": True,
                "confidence": best_score,
                "sources": [],
            }

        # In-scope: Generate grounded response using Groq
        try:
            client = _get_client()
            messages = self._build_messages(context, question)

            completion = client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=0.3,
                max_tokens=512,
            )
            answer_text = completion.choices[0].message.content.strip()

            # Double-check: If the LLM itself indicates it can't answer
            if FALLBACK_RESPONSE.lower() in answer_text.lower():
                transfer = True
            else:
                transfer = False

            self._add_to_history("Customer", question)
            self._add_to_history("Agent", answer_text)

            return {
                "response": answer_text,
                "transfer": transfer,
                "confidence": best_score,
                "sources": sources,
            }

        except Exception as e:
            logger.error(f"Groq LLM generation failed: {e}")
            error_response = (
                "I'm sorry, I'm having trouble processing your question right now. "
                "Let me transfer your call to a live agent who can help."
            )
            return {
                "response": error_response,
                "transfer": True,
                "confidence": 0.0,
                "sources": [],
            }

    def _add_to_history(self, role: str, text: str) -> None:
        """Add an exchange to the conversation history."""
        self.conversation_history.append({"role": role, "text": text})

    def reset(self) -> None:
        """Reset the conversation history for a new call."""
        self.conversation_history.clear()
        logger.info("Agent conversation history reset.")
