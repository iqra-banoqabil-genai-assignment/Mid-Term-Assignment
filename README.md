# Mid Term Assignment: PDF Q&A Bot (RAG)

A chatbot that answers questions about my Computer Science Chapter 2 PDF and shows the source page for each answer.

## How it works
1. The PDF is split into overlapping chunks, and each chunk keeps its page number.
2. Each chunk is converted into an embedding (numbers that capture meaning).
3. The question is embedded, and the 6 most similar chunks are found using cosine similarity.
4. The Gemini model answers using only those chunks.
5. The page numbers of those chunks are shown as sources.

## Tech used
Python, Gradio, pypdf, NumPy, Google Gemini API

## How to run
1. Install: `pip install -r requirements.txt`
2. Create a `.env` file with: `GEMINI_API_KEY=your_key_here`
3. Run: `python pdf_bot.py`
4. Open http://127.0.0.1:7860 and ask a question.

The app loads `Computer Ch 2.pdf` (included in this repo) automatically. To use another PDF, change `PDF_PATH` in `pdf_bot.py`.
