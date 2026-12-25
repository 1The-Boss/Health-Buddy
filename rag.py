import chromadb
import logging
from sentence_transformers import SentenceTransformer
from config import RETRIEVAL_MAX_DISTANCE, RETRIEVAL_TOP_K
from functools import lru_cache

logger = logging.getLogger(__name__)
col = chromadb.PersistentClient(path="./chroma_db").get_or_create_collection("health_docs", metadata={"hnsw:space": "cosine"})

@lru_cache(maxsize=1)
def embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def retrieve(query, k=RETRIEVAL_TOP_K, max_dist=RETRIEVAL_MAX_DISTANCE):
    if col.count() == 0:
        logger.warning("Chroma collection is empty; falling back to external sources")
        return []
    res = col.query(query_embeddings=embedding_model().encode([query]).tolist(), n_results=k,
                    include=["documents", "metadatas", "distances"])
    return [
        {
            "document": document,
            "source": metadata.get("source", "Unknown source"),
            "source_url": metadata.get("source_url", ""),
            "attribution": metadata.get("attribution", ""),
            "title": metadata.get("title", ""),
            "distance": distance,
        }
        for document, metadata, distance in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
        if distance <= max_dist
    ]
