def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """
    Splits a long text into smaller chunks using a simple sliding window approach (by word).
    This simulates sliding window attention without modifying the core transformer architecture.
    
    Args:
        text (str): The long document text.
        chunk_size (int): Number of words per chunk.
        overlap (int): Number of overlapping words between consecutive chunks to maintain context.
        
    Returns:
        list[str]: A list of text chunks.
    """
    words = text.split()
    chunks = []
    
    if not words:
        return []
        
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        
        # Advance by chunk_size minus the overlap
        i += (chunk_size - overlap)
        
        # Prevent infinite loops if chunk_size <= overlap
        if chunk_size <= overlap:
            break
            
    return chunks
