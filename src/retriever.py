try:
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np
except ImportError:
    SentenceTransformer = None
    faiss = None
    np = None

class ContextRetriever:
    """
    Handles context compression by embedding chunks and using FAISS
    for fast nearest-neighbor retrieval of relevant information.
    """
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        if SentenceTransformer is None:
            raise ImportError("Please install sentence-transformers, faiss-cpu, and numpy.")
        # Load a lightweight embedding model meant to run under 4GB RAM
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []
        
    def build_index(self, chunks: list[str]):
        """
        Embeds the text chunks and adds them to a FAISS index.
        """
        self.chunks = chunks
        if not chunks:
            return
            
        print(f"Embedding {len(chunks)} chunks for FAISS index...")
        embeddings = self.model.encode(chunks, convert_to_numpy=True)
        print("Embeddings generated.")
        
        dimension = embeddings.shape[1]
        # Use simple L2 distance for indexing (Cosine Similarity behavior if normalized, 
        # but SentenceTransformer standardizes well enough for basic L2 retrieval)
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        print("FAISS index built.")
        
    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """
        Retrieves the top_k most relevant chunks for a given query.
        """
        if not self.index or not self.chunks:
            return []
            
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        # distances, indices
        distances, indices = self.index.search(query_embedding, top_k)
        
        retrieved = []
        for idx in indices[0]:
            if 0 <= idx < len(self.chunks):
                retrieved.append(self.chunks[idx])
                
        return retrieved
