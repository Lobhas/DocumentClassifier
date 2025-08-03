# Virtual Environment & Package Setup Guide

## 🎯 **Setting Up a Clean Virtual Environment**

### 📋 **Why Use Virtual Environment?**

- **Isolation**: Keep project dependencies separate from system Python
- **Reproducibility**: Ensure consistent environment across different machines
- **Clean Installation**: Avoid conflicts with other Python projects
- **Easy Deployment**: Package everything for distribution

### 🚀 **Step-by-Step Setup**

#### **Step 1: Create Virtual Environment**

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

#### **Step 2: Install Dependencies**

```bash
# Upgrade pip
python -m pip install --upgrade pip

# Install the package in development mode
pip install -e .

# Or install dependencies manually
pip install -r requirements.txt
```

#### **Step 3: Install Additional Dependencies**

```bash
# Install spaCy English model
python -m spacy download en_core_web_sm

# Install NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 📦 **Package Installation Options**

#### **Option 1: Install as Package (Recommended)**

```bash
# Install in development mode
pip install -e .

# Now you can use the commands:
document-classifier classify your_documents.pdf
doc-train your_training_data.csv
doc-web
```

#### **Option 2: Install Dependencies Only**

```bash
# Install core dependencies
pip install -r requirements.txt

# Use the module directly
python -m document_classifier.cli classify your_documents.pdf
```

#### **Option 3: Create Wheel Package**

```bash
# Build wheel package
python setup.py bdist_wheel

# Install from wheel
pip install dist/document_classifier-1.0.0-py3-none-any.whl
```

### 🔧 **Development Setup**

#### **For Developers**

```bash
# Install with development dependencies
pip install -e .[dev]

# Run tests
pytest

# Format code
black document_classifier/

# Lint code
flake8 document_classifier/
```

#### **For Web Development**

```bash
# Install with web dependencies
pip install -e .[web]

# Start web interface
python -m document_classifier.cli web
```

### 📊 **Environment Verification**

#### **Check Installation**

```bash
# Verify package installation
python -c "import document_classifier; print('Package installed successfully')"

# Check available commands
document-classifier --help

# Test basic functionality
python -c "from document_classifier import DocumentClassifierApp; app = DocumentClassifierApp(); print('Core functionality working')"
```

#### **Test Dependencies**

```python
# Test all imports
import numpy as np
import pandas as pd
import sklearn
import spacy
import nltk
import PyPDF2
from docx import Document
from PIL import Image
import pytesseract
import textract
import click
import flask

print("All dependencies imported successfully!")
```

### 🚀 **Deployment Options**

#### **Option 1: Local Package**

```bash
# Build package
python setup.py sdist bdist_wheel

# Install on target machine
pip install dist/document_classifier-1.0.0.tar.gz
```

#### **Option 2: Docker Container**

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY . .

RUN pip install -e .

EXPOSE 5000
CMD ["python", "-m", "document_classifier.cli", "web"]
```

#### **Option 3: PyPI Distribution**

```bash
# Build and upload to PyPI
python setup.py sdist bdist_wheel
twine upload dist/*

# Install from PyPI
pip install document-classifier
```

### 📋 **Environment Management**

#### **Export Requirements**

```bash
# Export current environment
pip freeze > requirements.txt

# Export with specific format
pip list --format=freeze > requirements.txt
```

#### **Create Environment File**

```bash
# Create .env file for configuration
echo "MODEL_PATH=document_classifier_model.pkl" > .env
echo "LOG_LEVEL=INFO" >> .env
echo "WEB_HOST=0.0.0.0" >> .env
echo "WEB_PORT=5000" >> .env
```

#### **Environment Variables**

```bash
# Set environment variables
export DOCUMENT_CLASSIFIER_MODEL_PATH="models/custom_model.pkl"
export DOCUMENT_CLASSIFIER_LOG_LEVEL="DEBUG"
export DOCUMENT_CLASSIFIER_WEB_HOST="localhost"
export DOCUMENT_CLASSIFIER_WEB_PORT="5000"
```

### 🔍 **Troubleshooting**

#### **Common Issues**

1. **Import Errors**:
   ```bash
   # Reinstall package
   pip uninstall document-classifier
   pip install -e .
   ```

2. **Missing Dependencies**:
   ```bash
   # Install missing packages
   pip install --upgrade pip setuptools wheel
   pip install -r requirements.txt
   ```

3. **Virtual Environment Issues**:
   ```bash
   # Recreate virtual environment
   deactivate
   rm -rf venv
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   ```

4. **Permission Issues**:
   ```bash
   # Use user installation
   pip install --user -e .
   ```

### 📈 **Performance Optimization**

#### **Optimize for Production**

```bash
# Install optimized versions
pip install numpy --upgrade
pip install scikit-learn --upgrade
pip install spacy --upgrade

# Use pre-compiled wheels
pip install --only-binary=all -r requirements.txt
```

#### **Memory Optimization**

```python
# In your code, use memory-efficient settings
import gc
import psutil

# Monitor memory usage
def check_memory():
    process = psutil.Process()
    print(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.2f} MB")

# Clean up after processing
gc.collect()
```

### 🎯 **Best Practices**

#### **1. Environment Management**
- **Always use virtual environments** for Python projects
- **Pin dependency versions** in requirements.txt
- **Use separate environments** for development and production

#### **2. Package Structure**
- **Keep dependencies minimal** - only what's needed
- **Use entry points** for command-line tools
- **Include package data** (models, templates, etc.)

#### **3. Deployment**
- **Test in clean environment** before deployment
- **Use containerization** for consistent deployment
- **Monitor resource usage** in production

### 🚀 **Ready to Deploy!**

Your document classifier is now properly packaged and ready for deployment. Choose the installation method that best fits your needs:

- **Development**: Use `pip install -e .`
- **Production**: Use `pip install document-classifier`
- **Distribution**: Build wheels and distribute

**Next Steps:**
1. Set up your virtual environment
2. Install the package
3. Train your model
4. Deploy to production! 