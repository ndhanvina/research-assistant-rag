# RAG Research Assistant 📚

An end-to-end Retrieval-Augmented Generation (RAG) research assistant that allows you to upload PDF documents, ask questions with cited answers, generate summaries, and maintain conversational context.

## Features ✨

- **PDF Document Processing**: Upload and process PDF documents with automatic text extraction and chunking
- **Intelligent Q&A**: Ask questions about your documents and get answers with source citations
- **Document Summarization**: Generate comprehensive, brief, or bullet-point summaries of uploaded documents
- **Chat History**: Maintains conversation context across multiple queries
- **Source Citations**: Every answer includes citations pointing to specific pages in source documents
- **Persistent Storage**: Documents and embeddings persist across sessions using ChromaDB
- **Local LLM**: Runs completely locally using Ollama with no external API calls

## Technology Stack 🛠️

- **LLM**: Ollama with Mistral 7B Instruct
- **Embeddings**: Ollama with nomic-embed-text
- **Vector Database**: ChromaDB with persistent storage
- **Framework**: LangChain for RAG orchestration
- **Frontend**: Streamlit web interface
- **Document Processing**: PyMuPDF for PDF text extraction

## Prerequisites 📋

- Python 3.10 or higher
- Ollama installed and running
- ~8GB RAM minimum
- ~10GB disk space for models and ChromaDB

## Installation 🚀

### 1. Clone the Repository

```bash
cd rag-research-assistant
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Setup Ollama

#### Download Ollama
- Visit [ollama.ai](https://ollama.ai) and download for your platform
- Install and start the Ollama service

#### Download Required Models

```bash
# Download LLM model (Mistral 7B Instruct - ~4.1GB)
ollama pull mistral:7b-instruct

# Download embedding model (nomic-embed-text - ~274MB)
ollama pull nomic-embed-text
```

Verify models are installed:
```bash
ollama list
```

### 5. Configure Environment (Optional)

Copy the example environment file:
```bash
cp .env.example .env
```

Edit `.env` to customize settings if needed (defaults work well):
```env
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=mistral:7b-instruct
EMBEDDING_MODEL=nomic-embed-text
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

## Usage 💡

### Start the Application

```bash
streamlit run ui/streamlit_app.py
```

The application will open in your browser at `http://localhost:8501`

### Using the Application

#### 1. Upload Documents
- Click "Browse files" in the sidebar
- Select a PDF document
- Click "Process Document"
- Wait for processing to complete

#### 2. Ask Questions (Q&A Mode)
- Select "Q&A" mode in the sidebar
- Type your question in the chat input
- View answers with source citations
- Ask follow-up questions (maintains context)
- Click "View Sources" to see the source text

#### 3. Generate Summaries (Summarize Mode)
- Select "Summarize" mode in the sidebar
- Choose a document from the dropdown
- Select summary type (Comprehensive, Brief, or Bullet Points)
- Click "Generate Summary"

#### 4. Manage Documents
- View uploaded documents in the sidebar
- Click the trash icon (🗑️) to delete a document
- Use "Clear Chat History" to reset conversation

## Project Structure 📁

```
rag-research-assistant/
├── config/
│   ├── __init__.py
│   └── settings.py              # Configuration management
├── src/
│   ├── __init__.py
│   ├── document_processor.py    # PDF processing and chunking
│   ├── embeddings.py            # Embedding generation
│   ├── vector_store.py          # ChromaDB management
│   ├── llm_interface.py         # Ollama LLM wrapper
│   ├── rag_pipeline.py          # RAG orchestration
│   ├── chat_manager.py          # Chat history management
│   └── citation_handler.py      # Citation formatting
├── ui/
│   ├── __init__.py
│   └── streamlit_app.py         # Streamlit interface
├── data/
│   ├── uploads/                 # Temporary PDF storage
│   └── chroma_db/               # Persistent vector database
├── .env.example                 # Environment template
├── .gitignore
├── requirements.txt
└── README.md
```

## Configuration ⚙️

### Key Settings (in `.env` or `config/settings.py`)

- **CHUNK_SIZE**: Size of text chunks (default: 1000 characters)
- **CHUNK_OVERLAP**: Overlap between chunks (default: 200 characters)
- **RETRIEVAL_K**: Number of chunks to retrieve per query (default: 4)
- **MAX_CHAT_HISTORY**: Number of message pairs to keep in context (default: 5)
- **TEMPERATURE**: LLM temperature for generation (default: 0.7)

## Troubleshooting 🔧

### Ollama Not Running
**Error**: "Ollama server is not running"

**Solution**:
- Start Ollama service
- Check if running: `ollama list`
- Verify URL in `.env` matches your Ollama setup

### Model Not Found
**Error**: "Model 'mistral:7b-instruct' not found"

**Solution**:
```bash
ollama pull mistral:7b-instruct
ollama pull nomic-embed-text
```

### PDF Processing Fails
**Error**: "Invalid or unreadable PDF"

**Solution**:
- Ensure PDF is not corrupted
- Check if PDF has extractable text (not scanned images)
- Try a different PDF

### No Relevant Information Found
**Error**: "I couldn't find any relevant information..."

**Solution**:
- Upload documents relevant to your question
- Try rephrasing your question
- Check if documents were processed successfully

### Memory Issues
**Error**: Out of memory during processing

**Solution**:
- Process smaller PDFs
- Reduce CHUNK_SIZE in settings
- Close other applications
- Restart Ollama service

## Performance Tips 🚀

1. **Model Selection**: Mistral 7B offers good balance of speed and quality
2. **Chunk Size**: Larger chunks (1000+) preserve more context
3. **Retrieval K**: Start with 4, increase for more comprehensive answers
4. **Hardware**: GPU acceleration improves Ollama performance significantly

## Examples 📖

### Example Questions

```
- "What are the main findings of this research paper?"
- "Summarize the methodology section"
- "What conclusions did the authors reach?"
- "Compare the results from different experiments"
- "What future work do the authors suggest?"
```

### Example Workflow

1. Upload a research paper PDF
2. Ask: "What is the main topic of this paper?"
3. Follow up: "What methodology was used?"
4. Ask: "What were the key results?"
5. Switch to Summarize mode for a comprehensive summary

## Limitations ⚠️

- PDF must contain extractable text (scanned PDFs without OCR won't work)
- Large PDFs (100+ pages) may take time to process
- Context window is limited to recent conversation history
- Local models are less capable than cloud-based alternatives

## Future Enhancements 🔮

- Hybrid search (semantic + keyword)
- Re-ranking for better retrieval
- Support for DOCX, TXT files
- OCR for scanned PDFs
- Export chat history
- Multi-user support
- Advanced analytics dashboard

## Contributing 🤝

Contributions are welcome! Please feel free to submit issues or pull requests.

## License 📄

This project is licensed under the MIT License.

## Acknowledgments 🙏

- [Ollama](https://ollama.ai) for local LLM inference
- [LangChain](https://langchain.com) for RAG framework
- [ChromaDB](https://www.trychroma.com) for vector storage
- [Streamlit](https://streamlit.io) for the web interface
- [PyMuPDF](https://pymupdf.readthedocs.io) for PDF processing

## Support 💬

For issues, questions, or suggestions, please open an issue on GitHub.

---

**Built with ❤️ using LangChain, ChromaDB, Streamlit, and Ollama**
