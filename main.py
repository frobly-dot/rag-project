import os
import requests as req
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from retriever import retrieve

HF_TOKEN = os.environ.get("HF_TOKEN", "")

def call_llm(chunks: list[str], question: str) -> str:
    context = "\n\n---\n\n".join(chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    response = req.post(
        "https://router.huggingface.co/hf-inference/models/mistralai/Mistral-7B-Instruct-v0.3",
        headers={"Authorization": f"Bearer {HF_TOKEN}"},
        json={"inputs": prompt, "parameters": {"max_new_tokens": 300}}
    )
    result = response.json()
    # Return raw result for debugging
    if isinstance(result, list):
        return result[0]["generated_text"].split("Answer:")[-1].strip()
    return str(result)

class Query(BaseModel):
    question: str
    k: int = 5

@asynccontextmanager
async def lifespan(app):
    if not os.path.exists("./chroma_store"):
        from ingest import parse_pdf, chunk_text, embed_and_store
        text = parse_pdf("notes.pdf")
        chunks = chunk_text(text)
        embed_and_store(chunks)
    yield

app = FastAPI(title="RAG API", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(q: Query):
    if not q.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    chunks = retrieve(q.question, q.k)
    try:
        answer = call_llm(chunks, q.question)
    except Exception as e:
        answer = f"LLM error: {str(e)}"
    return {"answer": answer, "sources": chunks}
