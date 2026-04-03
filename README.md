# Anthro Answers — UPSC Anthropology Q&A

A RAG-based Q&A system powered by the Bhasme Anthropology corpus.

**Live Demo:** https://rag-project-lqyafucc5zqn9ygsb5unjd.streamlit.app  
**API:** https://frodo2690-rag-project.hf.space

## Stack
- FastAPI + ChromaDB + fastembed
- Llama 3.1 via HuggingFace Inference API
- Streamlit frontend
- Deployed on HuggingFace Spaces

## Evaluation Results

| k | Hit Rate | MRR |
|---|---|---|
| 3 | 1.00 | 0.90 |
| 5 | 1.00 | 0.90 |
| 10 | 1.00 | 0.90 |

## Setup
```bash
python ingest.py --pdf your_corpus.pdf
uvicorn main:app --reload --port 8000
streamlit run app.py
```
