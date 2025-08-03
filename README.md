# Document Classifier

A comprehensive AI/ML-based document classification system that can process various document types and automatically categorize them with detailed descriptions.

## 🚀 **Features**

- **Multi-format Support**: PDF, DOCX, DOC, TXT, Images (JPG, PNG, TIFF, BMP)
- **AI/ML Classification**: TF-IDF + Naive Bayes with customizable training
- **Information Extraction**: Automatic extraction of amounts, dates, vendors, products
- **OCR Support**: Text extraction from images and scanned documents
- **Web Interface**: Beautiful Flask-based web UI for easy document upload
- **CLI Interface**: Command-line tools for batch processing
- **Model Training**: Easy retraining with custom labeled data
- **Package Distribution**: Clean Python package structure for easy deployment

## 📦 **Installation**

### **Option 1: Install as Package (Recommended)**

```bash
# Clone the repository
git clone <repository-url>
cd DocumentClassifier

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

# Install package
pip install -e .

# Install additional dependencies
python -m spacy download en_core_web_sm
```

### **Option 2: Install Dependencies Only**

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## 🎯 **Quick Start**

### **Classify Documents**

```bash
# Using package commands
document-classifier classify your_documents.pdf

# Using module
python -m document_classifier.cli classify your_documents.pdf

# Multiple files
python -m document_classifier.cli classify *.pdf *.docx *.txt
```

### **Train Model**

```bash
# Train with CSV file
python -m document_classifier.cli train your_training_data.csv

# CSV format:
# text,label
# "amazon invoice for headphones","Amazon Invoice"
# "customer support request","Customer Support Ticket"
```

### **Web Interface**

```bash
# Start web server
python -m document_classifier.cli web

# Open browser to http://localhost:5000
```

## 📋 **Supported Document Types**

| Format | Extension | Processing Method |
|--------|-----------|------------------|
| **PDF** | `.pdf` | PyPDF2 + OCR fallback |
| **Word** | `.docx`, `.doc` | python-docx + textract |
| **Text** | `.txt` | Direct processing |
| **Images** | `.jpg`, `.png`, `.tiff`, `.bmp` | OCR (pytesseract) |

## 🎯 **Document Classes**

- **Amazon Invoice**: Purchase invoices from Amazon
- **Customer Support Ticket**: Support requests and tickets
- **Product Manual**: Product documentation and guides
- **Bank Statement**: Bank account statements
- **Utility Bill**: Electricity, water, gas bills
- **Receipt**: Purchase receipts from stores
- **Contract**: Legal agreements and contracts
- **Medical Document**: Medical reports and prescriptions
- **Academic Document**: Transcripts and certificates
- **Legal Document**: Legal papers and notices

## 🔧 **Usage Examples**

### **Programmatic Usage**

```python
from document_classifier import DocumentClassifierApp

# Initialize the app
app = DocumentClassifierApp()

# Process a single document
result = app.process_document("path/to/document.pdf")
print(f"Class: {result['class']}")
print(f"Confidence: {result['confidence']:.2%}")

# Process multiple documents
results = app.process_multiple_documents(["doc1.pdf", "doc2.docx", "doc3.txt"])

# Train with custom data
training_data = [
    ("amazon invoice for headphones", "Amazon Invoice"),
    ("customer support request", "Customer Support Ticket"),
    # Add more examples...
]
accuracy = app.train_with_examples(training_data)
print(f"Training accuracy: {accuracy:.2%}")
```

### **CLI Usage**

```bash
# Classify documents
python -m document_classifier.cli classify document1.pdf document2.docx

# Save results to JSON
python -m document_classifier.cli classify *.pdf -o results.json

# Train model
python -m document_classifier.cli train training_data.csv

# Start web interface
python -m document_classifier.cli web
```

## 📊 **Training Your Model**

### **Create Training Data**

Create a CSV file with your labeled examples:

```csv
text,label
"amazon invoice for headphones worth 1799 rs","Amazon Invoice"
"customer support ticket regarding product issue","Customer Support Ticket"
"product manual installation guide","Product Manual"
"bank statement with transactions","Bank Statement"
"electricity bill meter reading","Utility Bill"
```

### **Train the Model**

```bash
python -m document_classifier.cli train your_training_data.csv
```

### **Training Requirements**

- **Minimum**: 10 examples per class
- **Recommended**: 50+ examples per class
- **Excellent**: 100+ examples per class

See `TRAINING_GUIDE.md` for detailed training instructions.

## 🏗️ **Project Structure**

```
DocumentClassifier/
├── document_classifier/          # Main package
│   ├── __init__.py              # Package initialization
│   ├── core.py                  # Core functionality
│   └── cli.py                   # Command-line interface
├── sample_documents/            # Sample documents for testing
├── requirements.txt             # Python dependencies
├── setup.py                    # Package setup
├── README.md                   # This file
├── TRAINING_GUIDE.md           # Training instructions
├── VIRTUAL_ENV_SETUP.md        # Environment setup guide
└── sample_training_data.csv    # Sample training data
```

## 🔧 **Configuration**

### **Environment Variables**

```bash
export DOCUMENT_CLASSIFIER_MODEL_PATH="models/custom_model.pkl"
export DOCUMENT_CLASSIFIER_LOG_LEVEL="INFO"
export DOCUMENT_CLASSIFIER_WEB_HOST="localhost"
export DOCUMENT_CLASSIFIER_WEB_PORT="5000"
```

### **Model Configuration**

The model uses:
- **TF-IDF Vectorizer**: 1000 features, bigrams
- **Naive Bayes Classifier**: Multinomial with default parameters
- **Text Preprocessing**: Lowercase, stopword removal, lemmatization

## 🚀 **Deployment**

### **Local Package**

```bash
# Build package
python setup.py sdist bdist_wheel

# Install on target machine
pip install dist/document_classifier-1.0.0.tar.gz
```

### **Docker Deployment**

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY . .
RUN pip install -e .
EXPOSE 5000
CMD ["python", "-m", "document_classifier.cli", "web"]
```

### **Production Setup**

```bash
# Install with production dependencies
pip install document-classifier[web]

# Set up environment
export FLASK_ENV=production
export FLASK_DEBUG=0

# Start web server
python -m document_classifier.cli web
```

## 📈 **Performance**

### **Accuracy**

- **Default Model**: ~85% accuracy on sample data
- **Custom Training**: 90%+ accuracy with good training data
- **Processing Speed**: ~1-5 seconds per document (depending on size)

### **Memory Usage**

- **Model Loading**: ~50MB RAM
- **Document Processing**: ~10-100MB per document
- **Web Server**: ~100MB RAM

## 🔍 **Troubleshooting**

### **Common Issues**

1. **Import Errors**: Ensure virtual environment is activated
2. **Missing Dependencies**: Run `pip install -r requirements.txt`
3. **OCR Issues**: Install Tesseract OCR for image processing
4. **PDF Issues**: Install Poppler for better PDF processing

### **Getting Help**

- Check `VIRTUAL_ENV_SETUP.md` for environment issues
- Check `TRAINING_GUIDE.md` for training problems
- Review logs for detailed error messages

## 🤝 **Contributing**

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 **License**

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 **Acknowledgments**

- **scikit-learn**: Machine learning framework
- **spaCy**: Natural language processing
- **NLTK**: Text processing utilities
- **PyPDF2**: PDF text extraction
- **pytesseract**: OCR capabilities
- **Flask**: Web framework

---

**Ready to classify your documents?** Start with the quick examples above and check out the detailed guides for advanced usage!