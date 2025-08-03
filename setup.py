#!/usr/bin/env python3
"""
Setup script for Document Classifier Package
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="document-classifier",
    version="1.0.0",
    author="Document Classifier Team",
    author_email="your.email@example.com",
    description="A comprehensive AI/ML-based document classification system",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/document-classifier",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
        ],
        "web": [
            "flask>=2.0",
            "flask-cors>=3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "document-classifier=document_classifier.cli:main",
            "doc-classify=document_classifier.cli:classify_command",
            "doc-train=document_classifier.cli:train_command",
            "doc-web=document_classifier.cli:web_command",
        ],
    },
    include_package_data=True,
    package_data={
        "document_classifier": [
            "models/*.pkl",
            "data/*.csv",
            "templates/*.html",
            "static/*.css",
            "static/*.js",
        ],
    },
    keywords="document classification, machine learning, NLP, OCR, PDF processing",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/document-classifier/issues",
        "Source": "https://github.com/yourusername/document-classifier",
        "Documentation": "https://github.com/yourusername/document-classifier#readme",
    },
) 