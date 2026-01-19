"""
Document processing module for PDF ingestion and chunking.
"""

import fitz  # PyMuPDF
from typing import List, Dict, Any, BinaryIO
from datetime import datetime
import hashlib
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import settings


class DocumentProcessor:
    """Handles PDF document processing, extraction, and chunking."""

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        """
        Initialize document processor.

        Args:
            chunk_size: Size of text chunks (default from settings)
            chunk_overlap: Overlap between chunks (default from settings)
        """
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def validate_pdf(self, file_path: str) -> bool:
        """
        Validate if file is a readable PDF.

        Args:
            file_path: Path to PDF file

        Returns:
            True if valid PDF, False otherwise
        """
        try:
            doc = fitz.open(file_path)
            doc.close()
            return True
        except Exception:
            return False

    def extract_text_from_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Extract text from PDF with page information.

        Args:
            file_path: Path to PDF file

        Returns:
            List of dictionaries with page text and metadata
        """
        doc = fitz.open(file_path)
        pages = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()

            if text.strip():  # Only include pages with content
                pages.append({
                    'page_num': page_num + 1,  # 1-indexed
                    'text': text,
                    'char_count': len(text)
                })

        doc.close()
        return pages

    def generate_doc_id(self, filename: str, content: str = None) -> str:
        """
        Generate unique document ID based on filename and content.

        Args:
            filename: Name of the document
            content: Optional content for hash (more unique)

        Returns:
            Unique document ID
        """
        if content:
            hash_input = f"{filename}_{content[:1000]}"  # Use first 1000 chars
        else:
            hash_input = f"{filename}_{datetime.now().isoformat()}"

        return hashlib.md5(hash_input.encode()).hexdigest()

    def chunk_documents(
        self,
        pages: List[Dict[str, Any]],
        filename: str,
        doc_id: str
    ) -> List[Dict[str, Any]]:
        """
        Chunk document pages into smaller pieces with metadata.

        Args:
            pages: List of page dictionaries from extract_text_from_pdf
            filename: Original filename
            doc_id: Unique document ID

        Returns:
            List of chunk dictionaries with text and metadata
        """
        chunks = []
        chunk_id = 0

        for page_info in pages:
            page_num = page_info['page_num']
            text = page_info['text']

            # Split text into chunks
            text_chunks = self.text_splitter.split_text(text)

            for chunk_text in text_chunks:
                if chunk_text.strip():  # Only include non-empty chunks
                    chunks.append({
                        'text': chunk_text,
                        'metadata': {
                            'filename': filename,
                            'doc_id': doc_id,
                            'page_num': page_num,
                            'chunk_id': chunk_id,
                            'upload_date': datetime.now().isoformat(),
                            'char_count': len(chunk_text)
                        }
                    })
                    chunk_id += 1

        return chunks

    def process_pdf(
        self,
        file_path: str,
        filename: str = None
    ) -> Dict[str, Any]:
        """
        Complete PDF processing pipeline.

        Args:
            file_path: Path to PDF file
            filename: Optional filename (extracted from path if not provided)

        Returns:
            Dictionary containing chunks and document metadata

        Raises:
            ValueError: If PDF is invalid or cannot be processed
        """
        # Validate PDF
        if not self.validate_pdf(file_path):
            raise ValueError(f"Invalid or unreadable PDF: {file_path}")

        # Get filename
        if filename is None:
            filename = Path(file_path).name

        # Extract text from pages
        pages = self.extract_text_from_pdf(file_path)

        if not pages:
            raise ValueError(f"No text content found in PDF: {filename}")

        # Generate document ID
        all_text = " ".join([p['text'] for p in pages])
        doc_id = self.generate_doc_id(filename, all_text)

        # Chunk documents
        chunks = self.chunk_documents(pages, filename, doc_id)

        return {
            'doc_id': doc_id,
            'filename': filename,
            'total_pages': len(pages),
            'total_chunks': len(chunks),
            'chunks': chunks,
            'upload_date': datetime.now().isoformat()
        }

    def save_uploaded_file(self, uploaded_file: BinaryIO, upload_dir: str = None) -> str:
        """
        Save uploaded file to disk.

        Args:
            uploaded_file: Uploaded file object (from Streamlit)
            upload_dir: Directory to save file (default from settings)

        Returns:
            Path to saved file
        """
        upload_dir = upload_dir or str(settings.get_upload_path())
        upload_path = Path(upload_dir)
        upload_path.mkdir(parents=True, exist_ok=True)

        # Generate unique filename to avoid conflicts
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{uploaded_file.name}"
        file_path = upload_path / filename

        # Write file
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getvalue())

        return str(file_path)
