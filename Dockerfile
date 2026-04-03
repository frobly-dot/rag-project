FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install fastapi uvicorn chromadb fastembed groq pymupdf langchain langchain-text-splitters
EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
