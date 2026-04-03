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
        "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3",
        headers={"Authorization": f"Bearer {HF_TOKEN}"},
        json={"inputs": prompt, "parameters": {"max_new_tokens": 300}}
    )
    result = response.json()
    return result[0]["generated_text"].split("Answer:")[-1].strip()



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
