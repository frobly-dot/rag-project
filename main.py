import os
import requests as req
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from retriever import retrieve

HF_TOKEN = os.environ.get("HF_TOKEN", "")

def call_llm(chunks: list[str], question: str) -> str:
    context = "\n\n---\n\n".join(chunks)
    response = req.post(
        "https://router.huggingface.co/v1/chat/completions",
        headers={"Authorization": f"Bearer {HF_TOKEN}"},
        json={
            "model": "mistralai/Mistral-7B-Instruct-v0.3",
            "messages": [
                {"role": "system", "content": "Answer only from the context provided."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
            ],
            "max_tokens": 300
        }
    )
    result = response.json()
    if "choices" in result:
        return result["choices"][0]["message"]["content"]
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
