# multi_pdf_rag

Small project for multi-PDF RAG (repository of notes).

Quick cleanup & commit steps (run from project root):

```powershell
git rm --cached -r venv
git add .gitignore README.md requirements.txt
git commit -m "chore: add .gitignore and initial project files"
```

If you see CRLF warnings, configure Git on Windows to handle line endings:

```powershell
git config --global core.autocrlf true
```

Notes:
- `requirements.txt` appears to have been generated earlier via `pip freeze`.
- Removing `venv` from the index prevents committing environment packages.
\# Multi-PDF AI Research Assistant 📚



An AI-powered application to chat with multiple PDF documents using RAG (Retrieval Augmented Generation).



\## Features

\- Upload multiple PDFs

\- Ask questions in natural language

\- Get accurate answers from PDF content

\- View source references

\- Chat history



\## Tech Stack

\- Python

\- Streamlit

\- LangChain

\- FAISS

\- HuggingFace Embeddings

\- Groq (Llama 3.1)



\## How to Run

1\. Clone the repository

2\. Install dependencies: `pip install -r requirements.txt`

3\. Run: `python -m streamlit run app.py`

4\. Enter Groq API Key

5\. Upload PDFs and start chatting!



\## Author

Saipreetham

