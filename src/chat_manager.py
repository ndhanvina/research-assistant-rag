"""
Chat history management module.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
from config.settings import settings


class ChatManager:
    """Manages chat history and conversation context."""

    def __init__(self, max_history: int = None):
        """
        Initialize chat manager.

        Args:
            max_history: Maximum number of message pairs to keep (default from settings)
        """
        self.max_history = max_history or settings.MAX_CHAT_HISTORY
        self.messages: List[Dict[str, Any]] = []

    def add_message(
        self,
        role: str,
        content: str,
        sources: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Add a message to chat history.

        Args:
            role: Role of the message sender ('user' or 'assistant')
            content: Message content
            sources: Optional list of source documents (for assistant messages)
        """
        message = {
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat(),
            'sources': sources or []
        }
        self.messages.append(message)

        # Trim history if exceeds max (keep recent messages)
        self._trim_history()

    def _trim_history(self) -> None:
        """Trim message history to maintain max_history pairs."""
        # Calculate number of messages to keep (pairs * 2)
        max_messages = self.max_history * 2

        if len(self.messages) > max_messages:
            # Keep the most recent messages
            self.messages = self.messages[-max_messages:]

    def get_history(self) -> List[Dict[str, Any]]:
        """
        Get full chat history.

        Returns:
            List of message dictionaries
        """
        return self.messages.copy()

    def get_recent_history(self, n_pairs: int = None) -> List[Dict[str, Any]]:
        """
        Get recent chat history.

        Args:
            n_pairs: Number of message pairs to retrieve (default: max_history)

        Returns:
            List of recent message dictionaries
        """
        n_pairs = n_pairs or self.max_history
        n_messages = n_pairs * 2
        return self.messages[-n_messages:] if self.messages else []

    def format_history_for_prompt(self, n_pairs: int = None) -> str:
        """
        Format chat history as a string for LLM prompt.

        Args:
            n_pairs: Number of message pairs to include (default: max_history)

        Returns:
            Formatted history string
        """
        recent_messages = self.get_recent_history(n_pairs)

        if not recent_messages:
            return "No previous conversation."

        formatted_lines = []
        for msg in recent_messages:
            role = msg['role'].capitalize()
            content = msg['content']
            formatted_lines.append(f"{role}: {content}")

        return "\n".join(formatted_lines)

    def clear_history(self) -> None:
        """Clear all chat history."""
        self.messages = []

    def get_last_user_message(self) -> Optional[str]:
        """
        Get the last user message.

        Returns:
            Last user message content or None if no user messages
        """
        for msg in reversed(self.messages):
            if msg['role'] == 'user':
                return msg['content']
        return None

    def get_last_assistant_message(self) -> Optional[Dict[str, Any]]:
        """
        Get the last assistant message with sources.

        Returns:
            Last assistant message dictionary or None
        """
        for msg in reversed(self.messages):
            if msg['role'] == 'assistant':
                return msg
        return None

    def count_messages(self) -> Dict[str, int]:
        """
        Count messages by role.

        Returns:
            Dictionary with counts for each role
        """
        counts = {'user': 0, 'assistant': 0}
        for msg in self.messages:
            role = msg.get('role')
            if role in counts:
                counts[role] += 1
        return counts

    def export_history(self) -> str:
        """
        Export chat history as formatted text.

        Returns:
            Formatted chat history string
        """
        if not self.messages:
            return "No conversation history."

        lines = ["Chat History", "=" * 50, ""]

        for msg in self.messages:
            role = msg['role'].capitalize()
            content = msg['content']
            timestamp = msg.get('timestamp', '')

            lines.append(f"[{timestamp}] {role}:")
            lines.append(content)
            lines.append("")

            # Add sources if present
            sources = msg.get('sources', [])
            if sources:
                lines.append("Sources:")
                for source in sources:
                    filename = source.get('filename', 'Unknown')
                    page = source.get('page', 0)
                    lines.append(f"  - {filename}, Page {page}")
                lines.append("")

        return "\n".join(lines)

    def has_context(self) -> bool:
        """
        Check if there is any chat history.

        Returns:
            True if there are messages, False otherwise
        """
        return len(self.messages) > 0
