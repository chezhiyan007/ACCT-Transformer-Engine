from flask import Flask, render_template, request, jsonify
import traceback
import sys
import os

# Add the project root to sys.path so we can import src modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import ACCTPipeline

from src.parsers import extract_text_from_pdf, extract_text_from_url

app = Flask(__name__)

# Initialize pipeline once on startup
print("Starting up application and loading models...")
pipeline_system = ACCTPipeline()

@app.route('/')
def index():
    return render_template('index.html')
    
@app.route('/process', methods=['POST'])
def process():
    task_type = request.form.get('task', 'qa')
    question = request.form.get('question', '')
    input_mode = request.form.get('input_mode', 'text')
    
    context = ""
    
    try:
        # User defined settings
        chunk_size = int(request.form.get('chunk_size', 400))
        overlap = int(request.form.get('overlap', 50))
        top_k = int(request.form.get('top_k', 2))
        
        # Handle different input modes dynamically
        if input_mode == 'text':
            context = request.form.get('context', '')
            if not context.strip():
                return jsonify({"error": "Context text cannot be empty."}), 400
                
        elif input_mode == 'url':
            url = request.form.get('url', '')
            if not url.strip():
                return jsonify({"error": "URL cannot be empty."}), 400
            context = extract_text_from_url(url)
            
        elif input_mode == 'pdf':
            if 'file' not in request.files:
                return jsonify({"error": "No PDF file uploaded."}), 400
            file = request.files['file']
            if file.filename == '':
                return jsonify({"error": "No selected file."}), 400
            context = extract_text_from_pdf(file)
            
        if not context or len(context.strip()) == 0:
            return jsonify({"error": "Could not extract sufficient text context."}), 400

        # Execute Pipeline Models
        if task_type == 'qa':
            if not question:
                return jsonify({"error": "Question is required for QA task."}), 400
                
            baseline_exec = pipeline_system.run_baseline_qa(context, question)
            acct_exec = pipeline_system.run_acct_qa(context, question, chunk_size=chunk_size, overlap=overlap, top_k=top_k)
            
        elif task_type == 'summary':
            baseline_exec = pipeline_system.run_baseline_summary(context)
            acct_exec = pipeline_system.run_acct_summary(context, chunk_size=chunk_size, overlap=overlap, max_chunks=top_k)
            
        else:
            return jsonify({"error": "Invalid task type."}), 400
            
        response_data = {
            "baseline": {
                "output": baseline_exec["result"].get("text", ""),
                "time_sec": baseline_exec["time_sec"],
                "memory_mb": baseline_exec["memory_mb"],
                "chunks": []  # Baseline uses all text, no specific chunks
            },
            "acct": {
                "output": acct_exec["result"].get("text", ""),
                "time_sec": acct_exec["time_sec"],
                "memory_mb": acct_exec["memory_mb"],
                "chunks": acct_exec["result"].get("retrieved_chunks", [])
            },
            "extracted_length": len(context),
            "extracted_text": context
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Run in debug mode, host on 0.0.0.0 for access
    app.run(debug=True, port=5000)
