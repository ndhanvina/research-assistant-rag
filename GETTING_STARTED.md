# Getting Started with RAG Research Assistant 🚀

This guide will help you set up and run the RAG Research Assistant in just a few steps.

## Quick Start (5 minutes) ⚡

### Step 1: Install Ollama

1. Download Ollama from [https://ollama.ai](https://ollama.ai)
2. Install and start the Ollama application
3. Verify it's running by opening a terminal and typing:
   ```bash
   ollama list
   ```

### Step 2: Download AI Models

Open a terminal and run:
```bash
ollama pull mistral:7b-instruct
ollama pull nomic-embed-text
```

This will download:
- Mistral 7B Instruct (~4.1 GB) - for generating answers
- Nomic Embed Text (~274 MB) - for creating embeddings

### Step 3: Install Python Dependencies

```bash
# Navigate to the project directory
cd rag-research-assistant

# Create virtual environment (if not already created)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 4: Run Setup Check (Optional)

Verify everything is configured correctly:
```bash
python setup.py
```

### Step 5: Start the Application

**Windows users:**
```bash
run.bat
```

**Mac/Linux users:**
```bash
streamlit run ui/streamlit_app.py
```

The application will open automatically in your browser at `http://localhost:8501`

## First Time Usage 📖

### 1. Upload Your First Document

1. Look for the sidebar on the left
2. Find the "Upload Documents" section
3. Click "Browse files" and select a PDF
4. Click "Process Document"
5. Wait for processing (may take 30-60 seconds for first document)

### 2. Ask Your First Question

1. Make sure "Q&A" mode is selected in the sidebar
2. Type a question in the chat input at the bottom
3. Press Enter
4. View the answer with source citations
5. Click "View Sources" to see the original text

### 3. Try Document Summarization

1. Select "Summarize" mode in the sidebar
2. Choose your document from the dropdown
3. Select a summary type (Comprehensive, Brief, or Bullet Points)
4. Click "Generate Summary"

## Tips for Best Results 💡

### Asking Questions

**Good Questions:**
- "What are the main findings of this research?"
- "Summarize the methodology used in this study"
- "What conclusions does the author reach?"
- "Compare the results from different experiments"

**Less Effective:**
- Very vague questions like "Tell me about this"
- Questions about information not in the documents
- Questions requiring external knowledge

### Document Types

**Works Best With:**
- Research papers
- Technical reports
- Academic articles
- Documentation
- Books and chapters

**May Not Work Well:**
- Scanned PDFs without OCR
- Image-heavy documents
- Forms and tables
- Heavily formatted layouts

### Performance Tips

1. **Start Small**: Test with a shorter document first (5-10 pages)
2. **Be Specific**: Ask focused questions for better answers
3. **Use Context**: Ask follow-up questions to build on previous answers
4. **Check Citations**: Verify answers by clicking "View Sources"

## Common Issues & Solutions 🔧

### "Ollama server is not running"

**Problem**: The application can't connect to Ollama

**Solution**:
1. Make sure Ollama application is running
2. Check if it's at the default URL: `http://localhost:11434`
3. Restart Ollama if needed

### "Model not found"

**Problem**: Required AI models aren't downloaded

**Solution**:
```bash
ollama pull mistral:7b-instruct
ollama pull nomic-embed-text
```

### "No relevant information found"

**Problem**: The system can't find relevant content for your question

**Solution**:
1. Make sure you've uploaded relevant documents
2. Try rephrasing your question
3. Check if the document uploaded successfully
4. Verify the document contains searchable text

### Slow Performance

**Problem**: Processing or responses are slow

**Solution**:
1. First run is always slower (model loading)
2. Use smaller PDFs (< 50 pages)
3. Reduce retrieval chunks in settings
4. Close other applications
5. Consider using a GPU if available

### PDF Processing Fails

**Problem**: Can't process a specific PDF

**Solution**:
1. Ensure PDF contains extractable text (not just images)
2. Try opening the PDF in a reader first
3. Check if PDF is corrupted
4. Try a different PDF to isolate the issue

## Architecture Overview 🏗️

Understanding how it works (simplified):

```
1. PDF Upload → Text Extraction → Chunking
                                      ↓
2. Chunks → Embeddings → Vector Database (ChromaDB)
                                      ↓
3. Your Question → Embedding → Find Similar Chunks
                                      ↓
4. Relevant Chunks + Question → LLM → Answer with Citations
```

## What's Happening Behind the Scenes

1. **Upload**: PDF is split into ~1000 character chunks
2. **Embedding**: Each chunk is converted to a vector (768 dimensions)
3. **Storage**: Vectors stored in ChromaDB on your disk
4. **Query**: Your question is also converted to a vector
5. **Retrieval**: Find most similar document chunks (default: top 4)
6. **Generation**: LLM reads chunks and generates answer
7. **Citation**: System tracks which chunks were used

## Next Steps 🎯

Once you're comfortable with the basics:

1. **Experiment with Settings**: Modify `.env` to tune performance
2. **Upload Multiple Documents**: Build a larger knowledge base
3. **Try Different Questions**: Test the limits and capabilities
4. **Use Chat History**: Ask follow-up questions
5. **Compare Summaries**: Try different summary types

## Need Help? 💬

- Check the main [README.md](README.md) for detailed documentation
- Run `python setup.py` to diagnose issues
- Review the troubleshooting section in README.md
- Check Ollama documentation: [https://ollama.ai/docs](https://ollama.ai/docs)

## System Requirements Reminder 📊

- **Python**: 3.10 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **Disk**: ~10GB for models and data
- **OS**: Windows, Mac, or Linux

---

**You're all set! Enjoy using your RAG Research Assistant! 🎉**
