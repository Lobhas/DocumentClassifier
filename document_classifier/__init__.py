#!/usr/bin/env python3
"""
Document Classifier Package
A comprehensive AI/ML-based document classification system
"""

__version__ = "1.0.0"
__author__ = "Document Classifier Team"
__email__ = "your.email@example.com"

from .core import DocumentClassifierApp, DocumentProcessor, DocumentClassifier, InformationExtractor
from .cli import main, classify_command, train_command, web_command

__all__ = [
    "DocumentClassifierApp",
    "DocumentProcessor", 
    "DocumentClassifier",
    "InformationExtractor",
    "main",
    "classify_command",
    "train_command", 
    "web_command",
] 