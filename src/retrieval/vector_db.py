import faiss
import numpy as np
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from src.utils.logger import logger

class VectorDB:
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Loading embedding model: {embedding_model_name}")
        self.encoder = SentenceTransformer(embedding_model_name)
        self.embedding_dim = self.encoder.get_sentence_embedding_dimension()
        
        # Initialize FAISS index (L2 distance)
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.documents = [] # Store the actual text
        
    def build_index(self, corpus: List[str], batch_size: int = 32):
        """Encode and add documents to the FAISS index."""
        logger.info(f"Building index for {len(corpus)} documents...")
        self.documents = corpus
        
        embeddings = []
        for i in range(0, len(corpus), batch_size):
            batch = corpus[i:i+batch_size]
            batch_embeddings = self.encoder.encode(batch, convert_to_numpy=True)
            embeddings.append(batch_embeddings)
            
        embeddings_np = np.vstack(embeddings)
        self.index.add(embeddings_np)
        logger.info(f"Index built successfully. Total vectors: {self.index.ntotal}")
        
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve the top_k most similar documents for the query."""
        if self.index.ntotal == 0:
            logger.warning("Retrieval attempted on an empty index.")
            return []
            
        query_embedding = self.encoder.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.documents):
                results.append({
                    "content": self.documents[idx],
                    "score": float(dist),
                    "id": int(idx)
                })
        return results
