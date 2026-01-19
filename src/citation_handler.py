"""
Citation handler module for parsing and formatting citations.
"""

import re
from typing import List, Dict, Any, Tuple


class CitationHandler:
    """Handles citation parsing and formatting."""

    def __init__(self):
        """Initialize citation handler."""
        # Pattern to match citations like [Source: filename.pdf, Page 3]
        self.citation_pattern = r'\[Source:\s*([^,]+),\s*Page\s*(\d+)\]'

    def extract_citations(self, text: str) -> List[Dict[str, str]]:
        """
        Extract citations from text.

        Args:
            text: Text containing citations

        Returns:
            List of citation dictionaries
        """
        citations = []
        matches = re.finditer(self.citation_pattern, text, re.IGNORECASE)

        for match in matches:
            citations.append({
                'filename': match.group(1).strip(),
                'page': match.group(2).strip(),
                'full_citation': match.group(0)
            })

        return citations

    def format_sources(
        self,
        retrieved_docs: List[Dict[str, Any]]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Format retrieved documents into context string with citation markers.

        Args:
            retrieved_docs: List of retrieved document chunks with metadata

        Returns:
            Tuple of (formatted context string, list of sources)
        """
        context_parts = []
        sources = []

        for idx, doc in enumerate(retrieved_docs):
            text = doc.get('text', '')
            metadata = doc.get('metadata', {})

            filename = metadata.get('filename', 'Unknown')
            page_num = metadata.get('page_num', 0)

            # Format context with citation marker
            citation = f"[Source: {filename}, Page {page_num}]"
            context_parts.append(f"{text}\n{citation}")

            # Add to sources list
            sources.append({
                'filename': filename,
                'page': page_num,
                'text': text,
                'citation': citation,
                'doc_id': metadata.get('doc_id', ''),
                'chunk_id': metadata.get('chunk_id', idx)
            })

        context_string = "\n\n".join(context_parts)
        return context_string, sources

    def create_citation_list(self, sources: List[Dict[str, Any]]) -> str:
        """
        Create a formatted citation list.

        Args:
            sources: List of source dictionaries

        Returns:
            Formatted citation list string
        """
        if not sources:
            return "No sources cited."

        citation_lines = []
        seen_sources = set()

        for source in sources:
            filename = source.get('filename', 'Unknown')
            page = source.get('page', 0)
            source_key = f"{filename}::{page}"

            if source_key not in seen_sources:
                citation_lines.append(f"- {filename}, Page {page}")
                seen_sources.add(source_key)

        return "\n".join(citation_lines)

    def add_citations_to_response(
        self,
        response: str,
        sources: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Add citation information to response.

        Args:
            response: Generated response text
            sources: List of source documents

        Returns:
            Dictionary with response, citations, and sources
        """
        # Extract any citations mentioned in the response
        cited_sources = self.extract_citations(response)

        # Create citation list
        citation_list = self.create_citation_list(sources)

        return {
            'response': response,
            'citations': cited_sources,
            'citation_list': citation_list,
            'sources': sources,
            'num_sources': len(sources)
        }

    def validate_citations(
        self,
        response: str,
        available_sources: List[Dict[str, Any]]
    ) -> bool:
        """
        Validate that citations in response match available sources.

        Args:
            response: Generated response with citations
            available_sources: List of available source documents

        Returns:
            True if all citations are valid, False otherwise
        """
        cited_sources = self.extract_citations(response)

        # Create set of available sources
        available_set = set()
        for source in available_sources:
            filename = source.get('filename', '')
            page = source.get('page', 0)
            available_set.add(f"{filename}::{page}")

        # Check if all cited sources are available
        for citation in cited_sources:
            filename = citation.get('filename', '')
            page = citation.get('page', 0)
            if f"{filename}::{page}" not in available_set:
                return False

        return True

    def get_unique_sources(self, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Get unique sources from a list (removing duplicates).

        Args:
            sources: List of source dictionaries

        Returns:
            List of unique sources
        """
        unique = []
        seen = set()

        for source in sources:
            filename = source.get('filename', '')
            page = source.get('page', 0)
            key = f"{filename}::{page}"

            if key not in seen:
                unique.append(source)
                seen.add(key)

        return unique
