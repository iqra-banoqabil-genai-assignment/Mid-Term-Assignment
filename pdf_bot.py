import os
import numpy as np
import gradio as gr
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai

# 1. Setup
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
CHAT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"

chunks = []     # each item: {"text": ..., "page": ...}
vectors = None  # numbers representing each chunk

# 2. Turn text into embeddings (numbers)
def embed(texts):
    result = []
    for i in range(0, len(texts), 90):  # send in small batches
        res = client.models.embed_content(model=EMBED_MODEL, contents=texts[i:i + 90])
        result += [e.values for e in res.embeddings]
    return np.array(result)

# 3. Read PDF, split into chunks, embed them
def load_pdf(file):
    global chunks, vectors
    if file is None:
        return "Please upload a PDF."
    reader = PdfReader(file)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
for i in range(0, len(text), 1000):     # step 1000, chunk 1400 (overlap)
    piece = text[i:i + 1400].strip()       
            if piece:
                chunks.append({"text": piece, "page": page_num})
    vectors = embed([c["text"] for c in chunks])
    return f"Done! {len(reader.pages)} pages, {len(chunks)} chunks ready."

# 4. Answer a question
def ask(question, history):
    if vectors is None:
        return "Please upload a PDF first."
    q = embed([question])[0]
    scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    top = np.argsort(scores)[-6:][::-1]         # 6 most similar chunks
    context = "\n\n".join(f"[Page {chunks[i]['page']}] {chunks[i]['text']}" for i in top)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say 'I could not find this in the document.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    answer = client.models.generate_content(model=CHAT_MODEL, contents=prompt).text
    pages = sorted({chunks[i]["page"] for i in top})
    return f"{answer}\n\n📄 Sources: page(s) {pages}"

# 5. Simple UI
with gr.Blocks() as demo:
    gr.Markdown("# 📄 Chat with Your PDF")
    file = gr.File(label="Upload PDF", file_types=[".pdf"])
    status = gr.Textbox(label="Status", interactive=False)
    file.upload(load_pdf, file, status)
    gr.ChatInterface(ask)

demo.launch()