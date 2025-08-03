#!/usr/bin/env python3
"""
Multi-format Document Classifier
A comprehensive AI/ML-based document classification system that can process
various document types and automatically categorize them with detailed descriptions.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import click
from datetime import datetime

# Document processing imports
import PyPDF2
from docx import Document
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
import textract

# ML and NLP imports
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pickle
import spacy
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Handles extraction of text from various document formats."""
    
    def __init__(self):
        self.supported_extensions = {
            '.pdf': self._extract_pdf_text,
            '.docx': self._extract_docx_text,
            '.doc': self._extract_doc_text,
            '.txt': self._extract_txt_text,
            '.jpg': self._extract_image_text,
            '.jpeg': self._extract_image_text,
            '.png': self._extract_image_text,
            '.tiff': self._extract_image_text,
            '.bmp': self._extract_image_text
        }
        
        # Initialize NLTK components
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Try to load spaCy model
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Installing...")
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
    
    def extract_text(self, file_path: str) -> str:
        """Extract text from a document file."""
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        if extension not in self.supported_extensions:
            raise ValueError(f"Unsupported file format: {extension}")
        
        try:
            return self.supported_extensions[extension](file_path)
        except Exception as e:
            logger.error(f"Error extracting text from {file_path}: {str(e)}")
            return ""
    
    def _extract_pdf_text(self, file_path: Path) -> str:
        """Extract text from PDF files."""
        text = ""
        try:
            # Try PyPDF2 first
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            
            # If PyPDF2 doesn't extract text well, try OCR (only if Poppler is available)
            if len(text.strip()) < 100:
                logger.info(f"PyPDF2 extracted minimal text, trying OCR for {file_path}")
                try:
                    images = convert_from_path(file_path)
                    for image in images:
                        text += pytesseract.image_to_string(image) + "\n"
                except Exception as ocr_error:
                    logger.warning(f"OCR fallback failed (Poppler not available): {str(ocr_error)}")
                    logger.info("Continuing with PyPDF2 extracted text only")
                    
        except Exception as e:
            logger.error(f"Error processing PDF {file_path}: {str(e)}")
            text = ""
        
        return text
    
    def _extract_docx_text(self, file_path: Path) -> str:
        """Extract text from DOCX files."""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            logger.error(f"Error processing DOCX {file_path}: {str(e)}")
            return ""
    
    def _extract_doc_text(self, file_path: Path) -> str:
        """Extract text from DOC files."""
        try:
            text = textract.process(str(file_path)).decode('utf-8')
            return text
        except Exception as e:
            logger.error(f"Error processing DOC {file_path}: {str(e)}")
            return ""
    
    def _extract_txt_text(self, file_path: Path) -> str:
        """Extract text from TXT files."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    return file.read()
            except Exception as e:
                logger.error(f"Error processing TXT {file_path}: {str(e)}")
                return ""
    
    def _extract_image_text(self, file_path: Path) -> str:
        """Extract text from image files using OCR."""
        try:
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image)
            return text
        except Exception as e:
            logger.error(f"Error processing image {file_path}: {str(e)}")
            return ""
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess extracted text for better classification."""
        # Convert to lowercase
        text = text.lower()
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token.isalnum() and token not in self.stop_words]
        
        return ' '.join(tokens)

class DocumentClassifier:
    """AI/ML-based document classifier with training and prediction capabilities."""
    
    def __init__(self, model_path: str = "document_classifier_model.pkl"):
        self.model_path = model_path
        self.processor = DocumentProcessor()
        self.pipeline = None
        self.classes = [
            "Amazon Invoice", "Customer Support Ticket", "Product Manual",
            "Bank Statement", "Utility Bill", "Receipt", "Contract",
            "Medical Document", "Academic Document", "Legal Document"
        ]
        self.load_model()
    
    def load_model(self):
        """Load the trained model if it exists."""
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'rb') as f:
                    self.pipeline = pickle.load(f)
                logger.info("Loaded existing model")
            except Exception as e:
                logger.error(f"Error loading model: {str(e)}")
                self._create_default_model()
        else:
            self._create_default_model()
    
    def _create_default_model(self):
        """Create a default model with sample training data."""
        logger.info("Creating default model with sample data")
        
        # Sample training data
        sample_data = [
            ("amazon invoice headphones worth 1799 rs", "Amazon Invoice"),
            ("amazon order confirmation delivery address", "Amazon Invoice"),
            ("customer support ticket issue with product", "Customer Support Ticket"),
            ("technical support request help needed", "Customer Support Ticket"),
            ("product manual installation instructions", "Product Manual"),
            ("user guide troubleshooting steps", "Product Manual"),
            ("bank statement account balance transaction", "Bank Statement"),
            ("monthly statement credit debit entries", "Bank Statement"),
            ("electricity bill meter reading amount", "Utility Bill"),
            ("water bill consumption charges payment", "Utility Bill"),
            ("receipt purchase item price tax", "Receipt"),
            ("sales receipt store name date", "Receipt"),
            ("contract agreement terms conditions", "Contract"),
            ("legal agreement signature parties", "Contract"),
            ("medical report diagnosis treatment", "Medical Document"),
            ("prescription medicine dosage instructions", "Medical Document"),
            ("academic transcript grades courses", "Academic Document"),
            ("certificate degree university graduation", "Academic Document"),
            ("legal document court filing case", "Legal Document"),
            ("legal notice attorney client", "Legal Document")
        ]
        
        texts, labels = zip(*sample_data)
        
        # Create and train pipeline
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=1000, ngram_range=(1, 2))),
            ('classifier', MultinomialNB())
        ])
        
        self.pipeline.fit(texts, labels)
        self.save_model()
    
    def save_model(self):
        """Save the trained model."""
        try:
            with open(self.model_path, 'wb') as f:
                pickle.dump(self.pipeline, f)
            logger.info("Model saved successfully")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
    
    def train(self, training_data: List[Tuple[str, str]]):
        """Train the model with new data."""
        texts, labels = zip(*training_data)
        
        # Create new pipeline
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=1000, ngram_range=(1, 2))),
            ('classifier', MultinomialNB())
        ])
        
        # Train the model
        self.pipeline.fit(texts, labels)
        self.save_model()
        
        # Evaluate model
        y_pred = self.pipeline.predict(texts)
        accuracy = accuracy_score(labels, y_pred)
        logger.info(f"Model trained with accuracy: {accuracy:.2f}")
        
        return accuracy
    
    def predict(self, text: str) -> Tuple[str, float]:
        """Predict the class of a document."""
        if self.pipeline is None:
            raise ValueError("Model not loaded or trained")
        
        processed_text = self.processor.preprocess_text(text)
        prediction = self.pipeline.predict([processed_text])[0]
        confidence = max(self.pipeline.predict_proba([processed_text])[0])
        
        return prediction, confidence

class InformationExtractor:
    """Extracts detailed information from documents using NLP."""
    
    def __init__(self):
        self.processor = DocumentProcessor()
        
    def extract_information(self, text: str, doc_type: str) -> Dict[str, Any]:
        """Extract relevant information based on document type."""
        doc = self.processor.nlp(text)
        
        info = {
            'amount': self._extract_amount(text),
            'date': self._extract_date(text),
            'vendor': self._extract_vendor(text, doc_type),
            'product': self._extract_product(text, doc_type),
            'description': self._generate_description(text, doc_type)
        }
        
        return info
    
    def _extract_amount(self, text: str) -> Optional[str]:
        """Extract monetary amounts from text."""
        import re
        # Look for currency patterns
        patterns = [
            r'Rs\.?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)',
            r'₹\s*(\d+(?:,\d{3})*(?:\.\d{2})?)',
            r'\$(\d+(?:,\d{3})*(?:\.\d{2})?)',
            r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:Rs|₹|\$)',
            r'Total[:\s]*(\d+(?:,\d{3})*(?:\.\d{2})?)',
            r'Amount[:\s]*(\d+(?:,\d{3})*(?:\.\d{2})?)'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                return matches[0]
        return None
    
    def _extract_date(self, text: str) -> Optional[str]:
        """Extract dates from text."""
        import re
        # Look for date patterns
        patterns = [
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            r'(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})',
            r'(\d{4}-\d{2}-\d{2})'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                return matches[0]
        return None
    
    def _extract_vendor(self, text: str, doc_type: str) -> Optional[str]:
        """Extract vendor/seller information."""
        if doc_type == "Amazon Invoice":
            return "Amazon"
        
        # Look for common vendor patterns
        import re
        patterns = [
            r'(?:from|by|seller|vendor)[:\s]*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:Inc|Corp|LLC|Ltd)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                return matches[0]
        return None
    
    def _extract_product(self, text: str, doc_type: str) -> Optional[str]:
        """Extract product information."""
        if doc_type == "Amazon Invoice":
            # Look for product names after common keywords
            import re
            patterns = [
                r'(?:Item|Product|Order)[:\s]*([A-Za-z\s]+?)(?:\s+\d|Rs|₹|\$)',
                r'(?:Purchased|Bought)[:\s]*([A-Za-z\s]+?)(?:\s+\d|Rs|₹|\$)',
            ]
            
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    return matches[0].strip()
        
        return None
    
    def _generate_description(self, text: str, doc_type: str) -> str:
        """Generate a detailed description of the document."""
        amount = self._extract_amount(text)
        product = self._extract_product(text, doc_type)
        vendor = self._extract_vendor(text, doc_type)
        
        description_parts = []
        
        if doc_type == "Amazon Invoice":
            if product and amount:
                description_parts.append(f"{product} worth {amount} Rs")
            elif amount:
                description_parts.append(f"purchase worth {amount} Rs")
            description_parts.append("from Amazon")
        
        elif doc_type == "Customer Support Ticket":
            description_parts.append("support request")
            if product:
                description_parts.append(f"regarding {product}")
        
        elif doc_type == "Product Manual":
            if product:
                description_parts.append(f"manual for {product}")
            else:
                description_parts.append("product manual")
        
        elif doc_type == "Bank Statement":
            description_parts.append("bank statement")
            if amount:
                description_parts.append(f"with transactions")
        
        elif doc_type == "Utility Bill":
            description_parts.append("utility bill")
            if amount:
                description_parts.append(f"amounting to {amount} Rs")
        
        elif doc_type == "Receipt":
            if product and amount:
                description_parts.append(f"receipt for {product} worth {amount} Rs")
            elif amount:
                description_parts.append(f"receipt worth {amount} Rs")
        
        else:
            description_parts.append(f"{doc_type.lower()}")
        
        return " ".join(description_parts)

class DocumentClassifierApp:
    """Main application class that orchestrates the document classification process."""
    
    def __init__(self):
        self.classifier = DocumentClassifier()
        self.extractor = InformationExtractor()
        self.processor = DocumentProcessor()
    
    def process_document(self, file_path: str) -> Dict[str, Any]:
        """Process a single document and return classification results."""
        try:
            # Extract text
            text = self.processor.extract_text(file_path)
            if not text.strip():
                raise ValueError("No text could be extracted from the document")
            
            # Classify document
            doc_type, confidence = self.classifier.predict(text)
            
            # Extract detailed information
            info = self.extractor.extract_information(text, doc_type)
            
            # Generate description
            description = info['description']
            if not description:
                description = f"{doc_type} document"
            
            result = {
                'file_path': file_path,
                'file_name': os.path.basename(file_path),
                'class': doc_type,
                'confidence': confidence,
                'description': description,
                'key_details': {
                    'Product': info['product'],
                    'Price': info['amount'],
                    'Date': info['date'],
                    'Vendor': info['vendor']
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing {file_path}: {str(e)}")
            return {
                'file_path': file_path,
                'file_name': os.path.basename(file_path),
                'error': str(e)
            }
    
    def process_multiple_documents(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """Process multiple documents and return results."""
        results = []
        
        for file_path in file_paths:
            logger.info(f"Processing: {file_path}")
            result = self.process_document(file_path)
            results.append(result)
        
        return results
    
    def train_with_examples(self, training_data: List[Tuple[str, str]]):
        """Train the model with new labeled examples."""
        return self.classifier.train(training_data)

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
def cli():
    """Multi-format Document Classifier CLI"""
    pass

@cli.command()
@click.argument('files', nargs=-1, type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output JSON file for results')
def classify(files, output):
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

@cli.command()
@click.argument('training_file', type=click.Path(exists=True))
def train(training_file):
    """Train the model with labeled examples from a CSV file."""
    try:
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

@cli.command()
def web():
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

if __name__ == '__main__':
    cli() 