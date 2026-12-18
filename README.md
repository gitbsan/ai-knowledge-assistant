# AI Knowledge Assistant

A Generative AI app that answers questions from your own documents.
Upload a PDF or TXT file, or paste text, and ask questions. It uses RAG
(Retrieval-Augmented Generation) and runs fully on your own computer
using local models through Ollama.

## Features
- Upload PDF or TXT files and index them
- Answers based only on your documents, with sources (file and page)
- Output types: answer a question, summarize, study notes + 5 MCQs
- Paste text to use as the source
- Free chat mode (no documents)
- Input validation and error handling

## Tools Used
- Python
- Streamlit
- Ollama (chat model: qwen2.5:7b, embedding model: nomic-embed-text)
- Custom JSON vector store with cosine similarity
- pypdf

## How to Run
1. Install Python and Ollama.
2. Download the models:
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
3. Install dependencies:
   python -m pip install -r requirements.txt
4. Start the app:
   python -m streamlit run app.py
5. Open http://localhost:8501 in your browser.

## Notes
- No API keys are needed.
- A sample test file is included: Sample_Handbook_for_RAG_Testing.pdf
- AI output can contain mistakes, so verify the answers.