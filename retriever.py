import chromadb
from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHROMA_PATH = "./chroma_store"
COLLECTION_NAME = "rag_corpus"

# Load once at import time
model = TextEmbedding(MODEL_NAME)
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def retrieve(query: str, k: int = 5) -> list[str]:
    q_emb = list(model.embed([query]))
    results = collection.query(query_embeddings=q_emb, n_results=k)
    return results["documents"][0]
