# ACCT: Enabling Long-Context Transformer Reasoning Under Memory Constraints

ACCT is a Python-based project implementing memory-efficient reasoning for transformer pipelines. It addresses the well-known Out-Of-Memory (OOM) and heavy truncation problems that occur when processing extremely large textual contexts on low-resource machines (4-8GB RAM). 

This tool intelligently incorporates text chunking with overlapping windows, context compression with lightweight embeddings (`all-MiniLM-L6-v2`), and fast FAISS-based retrieval mapping to pass *only* the most relevant subsections into the generative model (`flan-t5-small`).

## Features
- **Long-Context Handling (>10K Tokens)**: Subverts maximum sequence limitations. 
- **FAISS Retrieval**: High-speed, nearest-neighbor context mapping.
- **Side-by-Side Live Comparison**: Interactive UI testing the "Baseline" (passing full context) vs the "ACCT Approach".
- **Real-Time Resource Tracking**: Output metrics showing Execution Time and Peak Memory allocations in Megabytes.
- **Beautiful Glassmorphic Interface**: Fully dynamic and responsive modern Flask frontend.

## Architecture

1. **Chunker (`src/chunker.py`)**: Breaks massive text into chunks with defined overlapping token lengths to maintain continuous meaning across boundaries.
2. **Retriever (`src/retriever.py`)**: Compresses textual chunks into multi-dimensional arrays, initializing them inside a locally running, rapid FAISS `IndexFlatL2`.
3. **ACCT Pipeline (`src/pipeline.py`)**: Orchestrates the input data, fetching the required context limits matching the specific semantic user question or task, and sending it to a tiny HuggingFace generative model.

## Installation / Setup

**1. Clone/Navigate to the directory**
```bash
cd Acct_project
```

**2. Create a Virtual Environment**
```bash
python -m venv venv
.\venv\Scripts\activate   # On Windows
source venv/bin/activate  # On Linux/macOS
```

**3. Install Dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the Application**
```bash
python app.py
```

The application will begin loading the ML models iteratively and downloading them from HuggingFace natively if this is your first time. 

Once initialized, navigate to `http://localhost:5000` via your web browser to access the application.

## Usage
Simply drop a massive text block into the Document context box. 

1. **Question Answering**: Provide a target question. The baseline will wildly guess or truncate the file. The ACCT approach will extract precisely the chunks containing the question's answer and produce a reliable response with minimal memory impact.
2. **Summarization**: Generates aggregated multi-part chunked summaries to maintain global text context representation compared to a heavily truncated single-pass summary.

## Tech Stack
- **Languages**: Python 3.10+, HTML, Vanilla CSS, JS
- **Backend Framework**: Flask
- **Machine Learning Layer**: PyTorch, Transformers, Sentence-Transformers, FAISS
