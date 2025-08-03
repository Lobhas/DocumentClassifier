#!/usr/bin/env python3
"""
Command Line Interface for Document Classifier
"""

import os
import sys
import json
import click
from typing import List, Dict, Any
from .core import DocumentClassifierApp

def print_results(results: List[Dict[str, Any]]):
    """Print classification results in a user-friendly format."""
    print("\n" + "="*80)
    print("DOCUMENT CLASSIFICATION RESULTS")
    print("="*80)
    
    for i, result in enumerate(results, 1):
        if 'error' in result:
            print(f"\nDocument {i}: {result['file_name']}")
            print(f"Error: {result['error']}")
            continue
        
        print(f"\nDocument {i}: \"{result['description']}\"")
        print(f"File: {result['file_name']}")
        print(f"Class: {result['class']}")
        print(f"Confidence: {result['confidence']:.2%}")
        
        print("Key Details:")
        for key, value in result['key_details'].items():
            if value:
                print(f"  {key} – {value}")
    
    print("\n" + "="*80)

@click.group()
def main():
    """Multi-format Document Classifier CLI"""
    pass

@main.command()
@click.argument('files', nargs=-1, type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output JSON file for results')
def classify_command(files, output):
    """Classify one or more documents."""
    if not files:
        click.echo("Please provide at least one file to classify.")
        return
    
    app = DocumentClassifierApp()
    results = app.process_multiple_documents(files)
    
    # Print results
    print_results(results)
    
    # Save to JSON if requested
    if output:
        with open(output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        click.echo(f"\nResults saved to: {output}")

@main.command()
@click.argument('training_file', type=click.Path(exists=True))
def train_command(training_file):
    """Train the model with labeled examples from a CSV file."""
    try:
        import pandas as pd
        df = pd.read_csv(training_file)
        if 'text' not in df.columns or 'label' not in df.columns:
            click.echo("Training file must have 'text' and 'label' columns.")
            return
        
        training_data = list(zip(df['text'], df['label']))
        app = DocumentClassifierApp()
        accuracy = app.train_with_examples(training_data)
        
        click.echo(f"Model trained successfully with accuracy: {accuracy:.2%}")
        
    except Exception as e:
        click.echo(f"Error training model: {str(e)}")

@main.command()
def web_command():
    """Start the web interface."""
    from flask import Flask, request, jsonify, render_template_string
    import os
    
    app = Flask(__name__)
    classifier_app = DocumentClassifierApp()
    
    # HTML template for the web interface
    html_template = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Document Classifier</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            h1 { color: #333; text-align: center; }
            .upload-form { text-align: center; margin: 30px 0; }
            input[type="file"] { margin: 10px; padding: 10px; }
            button { background: #007bff; color: white; padding: 12px 30px; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; }
            button:hover { background: #0056b3; }
            .results { margin-top: 30px; }
            .result-item { background: #f8f9fa; padding: 15px; margin: 10px 0; border-radius: 5px; border-left: 4px solid #007bff; }
            .error { border-left-color: #dc3545; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Document Classifier</h1>
            <div class="upload-form">
                <form method="post" enctype="multipart/form-data">
                    <input type="file" name="files" multiple accept=".pdf,.docx,.doc,.txt,.jpg,.jpeg,.png,.tiff,.bmp">
                    <br>
                    <button type="submit">Classify Documents</button>
                </form>
            </div>
            <div class="results" id="results"></div>
        </div>
        
        <script>
            document.querySelector('form').onsubmit = function(e) {
                e.preventDefault();
                const formData = new FormData(this);
                
                fetch('/classify', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    const resultsDiv = document.getElementById('results');
                    resultsDiv.innerHTML = '';
                    
                    data.forEach((result, index) => {
                        const div = document.createElement('div');
                        div.className = 'result-item' + (result.error ? ' error' : '');
                        
                        if (result.error) {
                            div.innerHTML = `
                                <h3>Document ${index + 1}: ${result.file_name}</h3>
                                <p><strong>Error:</strong> ${result.error}</p>
                            `;
                        } else {
                            div.innerHTML = `
                                <h3>Document ${index + 1}: "${result.description}"</h3>
                                <p><strong>File:</strong> ${result.file_name}</p>
                                <p><strong>Class:</strong> ${result.class}</p>
                                <p><strong>Confidence:</strong> ${(result.confidence * 100).toFixed(1)}%</p>
                                <h4>Key Details:</h4>
                                <ul>
                                    ${Object.entries(result.key_details).map(([key, value]) => 
                                        value ? `<li><strong>${key}:</strong> ${value}</li>` : ''
                                    ).join('')}
                                </ul>
                            `;
                        }
                        
                        resultsDiv.appendChild(div);
                    });
                })
                .catch(error => {
                    console.error('Error:', error);
                    document.getElementById('results').innerHTML = '<p style="color: red;">Error processing documents</p>';
                });
            };
        </script>
    </body>
    </html>
    """
    
    @app.route('/')
    def index():
        return render_template_string(html_template)
    
    @app.route('/classify', methods=['POST'])
    def classify_files():
        if 'files' not in request.files:
            return jsonify({'error': 'No files uploaded'})
        
        files = request.files.getlist('files')
        if not files or files[0].filename == '':
            return jsonify({'error': 'No files selected'})
        
        # Save uploaded files temporarily
        temp_files = []
        try:
            # Create temp directory if it doesn't exist
            temp_dir = os.path.join(os.getcwd(), 'temp_uploads')
            os.makedirs(temp_dir, exist_ok=True)
            
            for file in files:
                if file.filename:
                    temp_path = os.path.join(temp_dir, file.filename)
                    file.save(temp_path)
                    temp_files.append(temp_path)
            
            # Process documents
            results = classifier_app.process_multiple_documents(temp_files)
            
            # Clean up temp files
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                except:
                    pass
            
            return jsonify(results)
            
        except Exception as e:
            return jsonify({'error': str(e)})
    
    print("Starting web interface at http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)

if __name__ == "__main__":
    main() 