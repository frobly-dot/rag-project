import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from retriever import retrieve

@asynccontextmanager
async def lifespan(app):
    if not os.path.exists("./chroma_store"):
        from ingest import parse_pdf, chunk_text, embed_and_store
        text = parse_pdf("notes.pdf")
        chunks = chunk_text(text)
        embed_and_store(chunks)
    yield

app = FastAPI(title="RAG API", lifespan=lifespan)
groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
LLM_MODEL = "llama-3.1-8b-instant"


class Query(BaseModel):
    question: str
    k: int = 5


def call_llm(chunks: list[str], question: str) -> str:
    context = "\n\n---\n\n".join(chunks)
    response = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer the user's question "
                    "using ONLY the context provided. If the answer is not in "
                    "the context, say 'I could not find this in the document.'"
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ]
    )
    return response.choices[0].message.content


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Query):
    if not q.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    chunks = retrieve(q.question, q.k)
    answer = call_llm(chunks, q.question)
    return {"answer": answer, "sources": chunks}
