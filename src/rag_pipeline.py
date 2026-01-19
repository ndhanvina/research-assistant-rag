"""
RAG pipeline orchestration module.
"""

from typing import Dict, Any, Optional, List
from src.embeddings import OllamaEmbeddings
from src.vector_store import VectorStoreManager
from src.llm_interface import OllamaLLM
from src.citation_handler import CitationHandler
from src.chat_manager import ChatManager


class RAGPipeline:
    """Orchestrates the complete RAG workflow."""

    def __init__(
        self,
        vector_store: VectorStoreManager,
        embeddings: OllamaEmbeddings,
        llm: OllamaLLM,
        chat_manager: ChatManager
    ):
        """
        Initialize RAG pipeline.

        Args:
            vector_store: Vector store manager instance
            embeddings: Embeddings generator instance
            llm: LLM interface instance
            chat_manager: Chat manager instance
        """
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.llm = llm
        self.chat_manager = chat_manager
        self.citation_handler = CitationHandler()

        # System prompt for RAG
        self.system_prompt = """You are a helpful research assistant. Answer questions based strictly on the provided context from uploaded documents.

Always cite your sources using this exact format: [Source: filename.pdf, Page X]

If the context doesn't contain relevant information to answer the question, say so clearly. Do not make up information."""

    def query(
        self,
        question: str,
        k: int = None,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Execute RAG query pipeline.

        Args:
            question: User question
            k: Number of documents to retrieve
            filter_dict: Optional metadata filter for retrieval

        Returns:
            Dictionary with answer, sources, and metadata
        """
        try:
            # Step 1: Embed the query
            query_embedding = self.embeddings.embed_query(question)

            # Step 2: Retrieve relevant documents
            search_results = self.vector_store.similarity_search(
                query_embedding=query_embedding,
                k=k,
                filter_dict=filter_dict
            )

            # Check if any documents were retrieved
            if not search_results['documents']:
                return {
                    'answer': "I couldn't find any relevant information in the uploaded documents to answer your question. Please make sure you have uploaded relevant documents.",
                    'sources': [],
                    'citations': [],
                    'success': False,
                    'error': 'No documents retrieved'
                }

            # Step 3: Format retrieved documents with citations
            retrieved_docs = []
            for idx in range(len(search_results['documents'])):
                retrieved_docs.append({
                    'text': search_results['documents'][idx],
                    'metadata': search_results['metadatas'][idx]
                })

            context_string, sources = self.citation_handler.format_sources(retrieved_docs)

            # Step 4: Get chat history
            chat_history = self.chat_manager.format_history_for_prompt(n_pairs=3)

            # Step 5: Build the prompt
            prompt = self._build_prompt(question, context_string, chat_history)

            # Step 6: Generate answer
            answer = self.llm.generate(prompt, system_prompt=self.system_prompt)

            # Step 7: Process citations
            result = self.citation_handler.add_citations_to_response(answer, sources)

            # Add metadata
            result['success'] = True
            result['num_chunks_retrieved'] = len(retrieved_docs)
            result['question'] = question

            return result

        except Exception as e:
            return {
                'answer': f"An error occurred while processing your question: {str(e)}",
                'sources': [],
                'citations': [],
                'success': False,
                'error': str(e)
            }

    def _build_prompt(
        self,
        question: str,
        context: str,
        chat_history: str
    ) -> str:
        """
        Build the RAG prompt.

        Args:
            question: User question
            context: Context documents with citations
            chat_history: Formatted chat history

        Returns:
            Complete prompt string
        """
        prompt_parts = []

        # Add chat history if available
        if chat_history and chat_history != "No previous conversation.":
            prompt_parts.append(f"Previous Conversation:\n{chat_history}\n")

        # Add context
        prompt_parts.append(f"Context Documents:\n{context}\n")

        # Add question
        prompt_parts.append(f"Question: {question}\n")
        prompt_parts.append("Provide a comprehensive answer with citations:")

        return "\n".join(prompt_parts)

    def summarize_document(
        self,
        filename: str,
        summary_type: str = "comprehensive"
    ) -> Dict[str, Any]:
        """
        Generate a summary of a specific document.

        Args:
            filename: Name of the document to summarize
            summary_type: Type of summary ('comprehensive', 'brief', 'bullet')

        Returns:
            Dictionary with summary and metadata
        """
        try:
            # Retrieve all chunks for the document
            doc_results = self.vector_store.get_documents_by_filename(filename)

            if not doc_results['documents']:
                return {
                    'summary': f"No document found with filename: {filename}",
                    'success': False,
                    'error': 'Document not found'
                }

            # Combine all chunks (sort by chunk_id if available)
            chunks_with_metadata = []
            for idx in range(len(doc_results['documents'])):
                chunks_with_metadata.append({
                    'text': doc_results['documents'][idx],
                    'metadata': doc_results['metadatas'][idx]
                })

            # Sort by chunk_id to maintain order
            chunks_with_metadata.sort(
                key=lambda x: x['metadata'].get('chunk_id', 0)
            )

            # Combine text
            full_text = "\n\n".join([chunk['text'] for chunk in chunks_with_metadata])

            # Determine summary prompt based on type
            if summary_type == "brief":
                summary_instruction = "Provide a brief 2-3 sentence summary of the key points."
            elif summary_type == "bullet":
                summary_instruction = "Provide a bullet-point summary of the main topics and findings."
            else:  # comprehensive
                summary_instruction = "Provide a comprehensive summary covering the main topics, key findings, and important details."

            # Build summary prompt
            prompt = f"""Summarize the following document.

{summary_instruction}

Document: {filename}

Content:
{full_text[:8000]}

Summary:"""

            # Generate summary
            summary = self.llm.generate(
                prompt,
                system_prompt="You are a helpful assistant that creates clear and accurate summaries."
            )

            return {
                'summary': summary,
                'filename': filename,
                'num_chunks': len(chunks_with_metadata),
                'success': True
            }

        except Exception as e:
            return {
                'summary': f"An error occurred while summarizing: {str(e)}",
                'success': False,
                'error': str(e)
            }

    def get_document_info(self, filename: str) -> Dict[str, Any]:
        """
        Get information about a specific document.

        Args:
            filename: Name of the document

        Returns:
            Document metadata and statistics
        """
        try:
            doc_results = self.vector_store.get_documents_by_filename(filename)

            if not doc_results['documents']:
                return {
                    'found': False,
                    'error': 'Document not found'
                }

            # Extract metadata
            metadatas = doc_results['metadatas']
            pages = set()
            total_chars = 0

            for metadata in metadatas:
                pages.add(metadata.get('page_num', 0))
                total_chars += metadata.get('char_count', 0)

            return {
                'found': True,
                'filename': filename,
                'num_chunks': len(doc_results['documents']),
                'num_pages': len(pages),
                'total_characters': total_chars,
                'upload_date': metadatas[0].get('upload_date', 'Unknown') if metadatas else 'Unknown',
                'doc_id': metadatas[0].get('doc_id', 'Unknown') if metadatas else 'Unknown'
            }

        except Exception as e:
            return {
                'found': False,
                'error': str(e)
            }
