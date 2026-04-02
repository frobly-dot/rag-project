"""
Run once locally to parse, chunk, embed and store your corpus.
Usage: python ingest.py --pdf your_file.pdf
"""

import argparse
import fitz  # pymupdf
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHROMA_PATH = "./chroma_store"
COLLECTION_NAME = "rag_corpus"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def parse_pdf(path: str) -> str:
    doc = fitz.open(path)
    text = "\n".join([page.get_text() for page in doc])
    print(f"[ingest] Parsed {len(doc)} pages, {len(text)} characters")
    return text


def chunk_text(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_text(text)
    print(f"[ingest] Created {len(chunks)} chunks")
    return chunks


def embed_and_store(chunks: list[str]):
    model = TextEmbedding(MODEL_NAME)
    print("[ingest] Embedding chunks (this may take a minute)...")
    embeddings = list(model.embed(chunks))

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Delete existing collection to avoid duplicates on re-run
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        documents=chunks,
        embeddings=[e.tolist() for e in embeddings],
        ids=[str(i) for i in range(len(chunks))]
    )
    print(f"[ingest] Stored {len(chunks)} chunks in {CHROMA_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to your PDF file")
    args = parser.parse_args()

    text = parse_pdf(args.pdf)
    chunks = chunk_text(text)
    embed_and_store(chunks)
    print("[ingest] Done. Commit chroma_store/ to your repo.")
