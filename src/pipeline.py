from transformers import pipeline
import torch
import warnings

# Suppress warnings for a cleaner console
warnings.filterwarnings('ignore')

from src.utils import track_resources
from src.chunker import chunk_text
from src.retriever import ContextRetriever

class ACCTPipeline:
    def __init__(self, model_name="google/flan-t5-small"):
        print(f"Loading Generative Model: {model_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.retriever = ContextRetriever()
        print("Models loaded successfully.")
        
    def _generate(self, prompt: str, max_new_tokens: int = 50):
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
        outputs = self.model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens,
            early_stopping=True
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
    @track_resources
    def run_baseline_qa(self, context: str, question: str):
        """
        Baseline model: Passes the entire long context directly to the model.
        Due to max_length limitations, this will either truncate heavily or,
        if forced, use massive memory. We let the tokenizer truncate naturally
        but it processes the huge string anyway.
        """
        prompt = f"answer the question based on the context.\nContext: {context}\nQuestion: {question}"
        # Setting max_new_tokens to avoid truncation warnings on the output side
        return {"text": self._generate(prompt, max_new_tokens=50)}
        
    @track_resources
    def run_acct_qa(self, context: str, question: str, chunk_size=400, overlap=50, top_k=2):
        """
        ACCT approach:
        1. Chunk context with overlap
        2. Build FAISS index of chunks
        3. Retrieve Top-K relevant chunks
        4. Pass only retrieved chunks to the model
        """
        # 1. Chunking
        chunks = chunk_text(context, chunk_size=chunk_size, overlap=overlap)
        
        # 2 & 3. Context Compression & Retrieval
        self.retriever.build_index(chunks)
        relevant_chunks = self.retriever.retrieve(question, top_k=top_k)
        
        compressed_context = "\n...\n".join(relevant_chunks)
        
        # 4. Generative processing on smaller context
        prompt = f"answer the question based on the context.\nContext: {compressed_context}\nQuestion: {question}"
        ans = self._generate(prompt, max_new_tokens=50)
        return {"text": ans, "retrieved_chunks": relevant_chunks}

    @track_resources
    def run_baseline_summary(self, context: str):
        """
        Baseline: Try to summarize the whole text in one shot.
        """
        prompt = f"summarize: {context}"
        return {"text": self._generate(prompt, max_new_tokens=150)}
        
    @track_resources
    def run_acct_summary(self, context: str, chunk_size=400, overlap=0, max_chunks=3):
        """
        ACCT Summary approach:
        Hierarchical or partial summarization. To save memory, we can either:
        A. Summarize top important chunks (using an embedding centroid approach).
        B. Iteratively summarize.
        Here we employ a simple "take first, middle, last" chunk or just
        first N chunks if we don't have time to cluster, simulating a fast global skim.
        """
        chunks = chunk_text(context, chunk_size=chunk_size, overlap=overlap)
        
        if len(chunks) <= max_chunks:
            selected_chunks = chunks
        else:
            # Simple heuristic: Beginning, Middle, End
            mid = len(chunks) // 2
            selected_chunks = [chunks[0], chunks[mid], chunks[-1]]
            
        # Compress them heavily
        summaries = []
        for c in selected_chunks:
            prompt = f"summarize: {c}"
            # small temporary summary
            out = self._generate(prompt, max_new_tokens=50)
            summaries.append(out)
            
        # Final summary
        combined_summaries = " ".join(summaries)
        final_prompt = f"summarize: {combined_summaries}"
        final_out = self._generate(final_prompt, max_new_tokens=100)
        
        return {"text": final_out, "retrieved_chunks": selected_chunks}
