"""
Streamlit UI for RAG Research Assistant.
"""

import streamlit as st
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.document_processor import DocumentProcessor
from src.embeddings import OllamaEmbeddings
from src.vector_store import VectorStoreManager
from src.llm_interface import OllamaLLM
from src.chat_manager import ChatManager
from src.rag_pipeline import RAGPipeline
from config.settings import settings


# Page configuration
st.set_page_config(
    page_title="RAG Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'chat_manager' not in st.session_state:
        st.session_state.chat_manager = ChatManager()

    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = VectorStoreManager()

    if 'embeddings' not in st.session_state:
        st.session_state.embeddings = OllamaEmbeddings()

    if 'llm' not in st.session_state:
        st.session_state.llm = OllamaLLM()

    if 'rag_pipeline' not in st.session_state:
        st.session_state.rag_pipeline = RAGPipeline(
            vector_store=st.session_state.vector_store,
            embeddings=st.session_state.embeddings,
            llm=st.session_state.llm,
            chat_manager=st.session_state.chat_manager
        )

    if 'document_processor' not in st.session_state:
        st.session_state.document_processor = DocumentProcessor()

    if 'mode' not in st.session_state:
        st.session_state.mode = "Q&A"


def check_ollama_status():
    """Check if Ollama is running and models are available."""
    try:
        llm_available = st.session_state.llm.check_connection()
        if not llm_available:
            return False, "Ollama server is not running"

        llm_model_available = st.session_state.llm.check_model_availability()
        embedding_model_available = st.session_state.embeddings.check_model_availability()

        if not llm_model_available:
            return False, f"LLM model '{settings.LLM_MODEL}' not found. Run: ollama pull {settings.LLM_MODEL}"

        if not embedding_model_available:
            return False, f"Embedding model '{settings.EMBEDDING_MODEL}' not found. Run: ollama pull {settings.EMBEDDING_MODEL}"

        return True, "All systems operational"

    except Exception as e:
        return False, f"Error checking Ollama: {str(e)}"


def sidebar():
    """Render sidebar with document management and settings."""
    with st.sidebar:
        st.title("📚 RAG Research Assistant")

        # System status
        st.subheader("System Status")
        status, message = check_ollama_status()
        if status:
            st.success(message)
        else:
            st.error(message)
            st.info("Please start Ollama and ensure models are downloaded.")

        st.divider()

        # Mode selection
        st.subheader("Mode")
        st.session_state.mode = st.selectbox(
            "Select mode",
            ["Q&A", "Summarize"],
            index=0 if st.session_state.mode == "Q&A" else 1
        )

        st.divider()

        # Document upload
        st.subheader("Upload Documents")
        uploaded_file = st.file_uploader(
            "Upload PDF",
            type=['pdf'],
            help="Upload a PDF document to add to the knowledge base"
        )

        if uploaded_file is not None:
            if st.button("Process Document", type="primary"):
                process_uploaded_document(uploaded_file)

        st.divider()

        # Document list
        st.subheader("Uploaded Documents")
        display_document_list()

        st.divider()

        # Chat management
        st.subheader("Chat Management")
        if st.button("Clear Chat History"):
            st.session_state.chat_manager.clear_history()
            st.success("Chat history cleared!")
            st.rerun()

        # Document count
        doc_count = st.session_state.vector_store.count_documents()
        st.metric("Total Chunks", doc_count)


def process_uploaded_document(uploaded_file):
    """Process and store uploaded PDF document."""
    with st.spinner("Processing document..."):
        try:
            # Save uploaded file
            file_path = st.session_state.document_processor.save_uploaded_file(uploaded_file)

            # Process PDF
            result = st.session_state.document_processor.process_pdf(
                file_path=file_path,
                filename=uploaded_file.name
            )

            # Generate embeddings
            chunks = result['chunks']
            texts = [chunk['text'] for chunk in chunks]
            metadatas = [chunk['metadata'] for chunk in chunks]

            with st.spinner("Generating embeddings..."):
                embeddings = st.session_state.embeddings.embed_documents(texts)

            # Store in vector database
            with st.spinner("Storing in vector database..."):
                st.session_state.vector_store.add_documents(
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadatas
                )

            st.success(f"✅ Successfully processed {uploaded_file.name}")
            st.info(f"📄 {result['total_pages']} pages, {result['total_chunks']} chunks created")
            st.rerun()

        except Exception as e:
            st.error(f"Error processing document: {str(e)}")


def display_document_list():
    """Display list of uploaded documents with delete option."""
    docs = st.session_state.vector_store.list_documents()

    if not docs:
        st.info("No documents uploaded yet")
        return

    for doc in docs:
        col1, col2 = st.columns([3, 1])

        with col1:
            st.text(doc['filename'])

        with col2:
            if st.button("🗑️", key=f"delete_{doc['filename']}"):
                delete_document(doc['filename'])


def delete_document(filename: str):
    """Delete a document from the vector store."""
    try:
        st.session_state.vector_store.delete_by_metadata({'filename': filename})
        st.success(f"Deleted {filename}")
        st.rerun()
    except Exception as e:
        st.error(f"Error deleting document: {str(e)}")


def display_chat_interface():
    """Display the main chat interface."""
    st.title("💬 Chat with Your Documents")

    # Display chat history
    messages = st.session_state.chat_manager.get_history()

    for message in messages:
        role = message['role']
        content = message['content']
        sources = message.get('sources', [])

        with st.chat_message(role):
            st.write(content)

            # Display sources if available
            if sources and role == 'assistant':
                with st.expander("📖 View Sources"):
                    unique_sources = {}
                    for source in sources:
                        key = f"{source['filename']}::Page {source['page']}"
                        if key not in unique_sources:
                            unique_sources[key] = source

                    for key, source in unique_sources.items():
                        st.write(f"**{source['filename']}** - Page {source['page']}")
                        with st.container():
                            st.caption(source['text'][:200] + "..." if len(source['text']) > 200 else source['text'])

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        handle_user_query(prompt)


def display_summarize_interface():
    """Display the document summarization interface."""
    st.title("📝 Document Summarization")

    docs = st.session_state.vector_store.list_documents()

    if not docs:
        st.warning("Please upload documents first to generate summaries.")
        return

    # Document selection
    selected_doc = st.selectbox(
        "Select a document to summarize",
        options=[doc['filename'] for doc in docs]
    )

    # Summary type selection
    summary_type = st.radio(
        "Summary type",
        ["Comprehensive", "Brief", "Bullet Points"],
        horizontal=True
    )

    # Generate summary button
    if st.button("Generate Summary", type="primary"):
        generate_summary(selected_doc, summary_type.lower().replace(" ", "_"))


def generate_summary(filename: str, summary_type: str):
    """Generate and display document summary."""
    with st.spinner("Generating summary..."):
        try:
            result = st.session_state.rag_pipeline.summarize_document(
                filename=filename,
                summary_type=summary_type
            )

            if result['success']:
                st.success("Summary generated successfully!")
                st.markdown("### Summary")
                st.write(result['summary'])

                st.info(f"Document: {result['filename']} | Chunks: {result['num_chunks']}")
            else:
                st.error(f"Error: {result.get('error', 'Unknown error')}")

        except Exception as e:
            st.error(f"Error generating summary: {str(e)}")


def handle_user_query(query: str):
    """Handle user query in Q&A mode."""
    # Add user message to chat
    st.session_state.chat_manager.add_message('user', query)

    # Display user message
    with st.chat_message("user"):
        st.write(query)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.rag_pipeline.query(query)

            if result['success']:
                answer = result['response']
                sources = result['sources']

                st.write(answer)

                # Display sources
                if sources:
                    with st.expander("📖 View Sources"):
                        unique_sources = {}
                        for source in sources:
                            key = f"{source['filename']}::Page {source['page']}"
                            if key not in unique_sources:
                                unique_sources[key] = source

                        for key, source in unique_sources.items():
                            st.write(f"**{source['filename']}** - Page {source['page']}")
                            with st.container():
                                st.caption(source['text'][:200] + "..." if len(source['text']) > 200 else source['text'])

                # Add assistant message to chat
                st.session_state.chat_manager.add_message('assistant', answer, sources)

            else:
                error_message = result.get('answer', 'An error occurred')
                st.error(error_message)
                st.session_state.chat_manager.add_message('assistant', error_message)


def main():
    """Main application entry point."""
    # Initialize session state
    initialize_session_state()

    # Render sidebar
    sidebar()

    # Render main interface based on mode
    if st.session_state.mode == "Q&A":
        display_chat_interface()
    else:
        display_summarize_interface()


if __name__ == "__main__":
    main()
