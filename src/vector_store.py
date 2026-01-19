"""
Vector store management using ChromaDB with persistence.
"""

import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Optional, Any
import uuid
from config.settings import settings


class VectorStoreManager:
    """Manages ChromaDB vector store with persistence."""

    def __init__(self, persist_directory: str = None, collection_name: str = None):
        """
        Initialize ChromaDB client with persistence.

        Args:
            persist_directory: Path for persistent storage
            collection_name: Name of the collection to use
        """
        self.persist_directory = persist_directory or str(settings.get_chroma_path())
        self.collection_name = collection_name or settings.COLLECTION_NAME

        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(
        self,
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        ids: Optional[List[str]] = None
    ) -> None:
        """
        Add documents with embeddings and metadata to the collection.

        Args:
            documents: List of document texts
            embeddings: List of embedding vectors
            metadatas: List of metadata dictionaries
            ids: Optional list of document IDs (generated if not provided)
        """
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in range(len(documents))]

        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = None,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Search for similar documents using query embedding.

        Args:
            query_embedding: Query embedding vector
            k: Number of results to return (default from settings)
            filter_dict: Optional metadata filter

        Returns:
            Dictionary containing ids, documents, metadatas, and distances
        """
        k = k or settings.RETRIEVAL_K

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=filter_dict
        )

        return {
            'ids': results['ids'][0] if results['ids'] else [],
            'documents': results['documents'][0] if results['documents'] else [],
            'metadatas': results['metadatas'][0] if results['metadatas'] else [],
            'distances': results['distances'][0] if results['distances'] else []
        }

    def delete_documents(self, doc_ids: List[str]) -> None:
        """
        Delete documents by IDs.

        Args:
            doc_ids: List of document IDs to delete
        """
        self.collection.delete(ids=doc_ids)

    def delete_by_metadata(self, filter_dict: Dict[str, Any]) -> None:
        """
        Delete documents by metadata filter.

        Args:
            filter_dict: Metadata filter for deletion
        """
        self.collection.delete(where=filter_dict)

    def get_all_documents(self) -> Dict[str, Any]:
        """
        Get all documents from the collection.

        Returns:
            Dictionary containing all documents with metadata
        """
        results = self.collection.get()
        return results

    def list_documents(self) -> List[Dict[str, Any]]:
        """
        List unique documents in the collection.

        Returns:
            List of document metadata (unique by filename)
        """
        all_docs = self.get_all_documents()
        if not all_docs['metadatas']:
            return []

        # Extract unique documents by filename
        unique_docs = {}
        for metadata in all_docs['metadatas']:
            filename = metadata.get('filename', 'Unknown')
            if filename not in unique_docs:
                unique_docs[filename] = {
                    'filename': filename,
                    'doc_id': metadata.get('doc_id', ''),
                    'upload_date': metadata.get('upload_date', ''),
                    'total_pages': metadata.get('total_pages', 0)
                }

        return list(unique_docs.values())

    def get_documents_by_filename(self, filename: str) -> Dict[str, Any]:
        """
        Get all chunks for a specific document.

        Args:
            filename: Name of the document file

        Returns:
            Dictionary containing document chunks
        """
        results = self.collection.get(
            where={"filename": filename}
        )
        return results

    def count_documents(self) -> int:
        """
        Count total number of chunks in collection.

        Returns:
            Number of document chunks
        """
        return self.collection.count()

    def reset_collection(self) -> None:
        """Delete all documents from the collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
