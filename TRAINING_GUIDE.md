# Model Training Guide

## 🎯 **How to Train Your Document Classifier Model**

### 📋 **Overview**

The document classifier uses **TF-IDF + Naive Bayes** for classification. You can train it with your own labeled data to improve accuracy for your specific use case.

### 🚀 **Training Methods**

#### **Method 1: Using CSV File (Recommended)**

1. **Create a training CSV file** with this format:
   ```csv
   text,label
   "amazon invoice for headphones worth 1799 rs","Amazon Invoice"
   "customer support ticket regarding product issue","Customer Support Ticket"
   "product manual installation guide","Product Manual"
   "bank statement with transactions","Bank Statement"
   "electricity bill meter reading","Utility Bill"
   "receipt from walmart for groceries","Receipt"
   "contract agreement terms conditions","Contract"
   "medical report diagnosis treatment","Medical Document"
   "academic transcript grades courses","Academic Document"
   "legal document court filing","Legal Document"
   ```

2. **Train the model**:
   ```bash
   # Using the package
   python -m document_classifier.cli train your_training_data.csv
   
   # Or using the old script
   python document_classifier.py train your_training_data.csv
   ```

#### **Method 2: Programmatic Training**

```python
from document_classifier import DocumentClassifierApp

# Prepare training data
training_data = [
    ("amazon invoice for headphones worth 1799 rs", "Amazon Invoice"),
    ("customer support ticket regarding product issue", "Customer Support Ticket"),
    ("product manual installation guide", "Product Manual"),
    # Add more examples...
]

# Train the model
app = DocumentClassifierApp()
accuracy = app.train_with_examples(training_data)
print(f"Model trained with accuracy: {accuracy:.2%}")
```

### 📊 **Training Data Requirements**

#### **Minimum Requirements:**
- **At least 10 examples per class** for basic training
- **50+ examples per class** for good accuracy
- **100+ examples per class** for excellent accuracy

#### **Data Quality Tips:**
- **Diverse examples**: Include different variations of each document type
- **Real content**: Use actual document text, not just keywords
- **Balanced classes**: Try to have similar numbers of examples for each class
- **Clean text**: Remove unnecessary formatting, keep relevant content

### 🎯 **Supported Document Classes**

| Class | Description | Example Keywords |
|-------|-------------|------------------|
| **Amazon Invoice** | Amazon purchase invoices | amazon, invoice, order, purchase |
| **Customer Support Ticket** | Support requests | support, ticket, issue, help |
| **Product Manual** | Product documentation | manual, guide, instructions, user |
| **Bank Statement** | Bank account statements | bank, statement, account, balance |
| **Utility Bill** | Electricity, water, gas bills | utility, bill, electricity, water |
| **Receipt** | Purchase receipts | receipt, purchase, store, payment |
| **Contract** | Legal agreements | contract, agreement, terms, legal |
| **Medical Document** | Medical reports, prescriptions | medical, prescription, diagnosis |
| **Academic Document** | Transcripts, certificates | academic, transcript, certificate, degree |
| **Legal Document** | Legal papers, notices | legal, court, filing, notice |

### 📈 **Creating Custom Classes**

You can add new document classes by:

1. **Modify the core classes** in `document_classifier/core.py`:
   ```python
   self.classes = [
       "Amazon Invoice", "Customer Support Ticket", "Product Manual",
       "Bank Statement", "Utility Bill", "Receipt", "Contract",
       "Medical Document", "Academic Document", "Legal Document",
       "Your Custom Class"  # Add your new class
   ]
   ```

2. **Add training examples** for your new class:
   ```csv
   text,label
   "your custom document text","Your Custom Class"
   "another example of custom document","Your Custom Class"
   ```

3. **Retrain the model** with your new data.

### 🔧 **Advanced Training Options**

#### **Cross-Validation Training**
```python
from document_classifier import DocumentClassifierApp
from sklearn.model_selection import cross_val_score

app = DocumentClassifierApp()

# Perform cross-validation
scores = cross_val_score(app.classifier.pipeline, X, y, cv=5)
print(f"Cross-validation accuracy: {scores.mean():.2f} (+/- {scores.std() * 2:.2f})")
```

#### **Hyperparameter Tuning**
```python
from sklearn.model_selection import GridSearchCV

# Define parameter grid
param_grid = {
    'tfidf__max_features': [500, 1000, 2000],
    'tfidf__ngram_range': [(1, 1), (1, 2), (1, 3)],
    'classifier__alpha': [0.1, 0.5, 1.0]
}

# Perform grid search
grid_search = GridSearchCV(app.classifier.pipeline, param_grid, cv=5)
grid_search.fit(X_train, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best score: {grid_search.best_score_:.2f}")
```

### 📊 **Evaluating Model Performance**

#### **Accuracy Metrics**
```python
from sklearn.metrics import classification_report, confusion_matrix

# Get predictions
y_pred = app.classifier.pipeline.predict(X_test)

# Print detailed report
print(classification_report(y_test, y_pred))

# Print confusion matrix
print(confusion_matrix(y_test, y_pred))
```

#### **Confidence Analysis**
```python
# Get prediction probabilities
probabilities = app.classifier.pipeline.predict_proba(X_test)

# Analyze confidence distribution
for i, class_name in enumerate(app.classifier.classes):
    class_probs = probabilities[:, i]
    print(f"{class_name}: avg confidence = {class_probs.mean():.2f}")
```

### 🚀 **Best Practices**

#### **1. Data Preparation**
- **Clean your text**: Remove special characters, normalize spacing
- **Balance your dataset**: Ensure equal representation of classes
- **Validate your labels**: Double-check your training labels for accuracy

#### **2. Training Process**
- **Start small**: Begin with 10-20 examples per class
- **Iterate**: Add more examples based on misclassifications
- **Test regularly**: Evaluate on a separate test set

#### **3. Model Evaluation**
- **Use cross-validation**: Get reliable performance estimates
- **Monitor confidence**: Low confidence indicates uncertain predictions
- **Analyze errors**: Understand which documents are misclassified

### 📋 **Example Training Workflow**

1. **Collect Data**:
   ```bash
   # Create training data
   echo "text,label" > training_data.csv
   echo "amazon invoice for headphones,Amazon Invoice" >> training_data.csv
   echo "customer support request,Customer Support Ticket" >> training_data.csv
   # Add more examples...
   ```

2. **Train Model**:
   ```bash
   python -m document_classifier.cli train training_data.csv
   ```

3. **Test Results**:
   ```bash
   python -m document_classifier.cli classify test_documents/*.txt
   ```

4. **Iterate**: Add more training examples based on results

### 🎯 **Troubleshooting**

#### **Low Accuracy Issues**
- **Add more training examples** for poorly performing classes
- **Check data quality** - ensure labels are correct
- **Balance your dataset** - equal examples per class
- **Clean your text** - remove irrelevant content

#### **Overfitting Issues**
- **Reduce model complexity** - fewer features
- **Add regularization** - increase alpha parameter
- **Use cross-validation** - ensure generalizable performance

#### **Underfitting Issues**
- **Add more features** - increase max_features
- **Add more training data** - more diverse examples
- **Try different algorithms** - experiment with other classifiers

### 📈 **Performance Monitoring**

Track your model's performance over time:

```python
import json
from datetime import datetime

# Log training results
training_log = {
    'date': datetime.now().isoformat(),
    'accuracy': accuracy,
    'training_samples': len(training_data),
    'classes': app.classifier.classes
}

with open('training_log.json', 'a') as f:
    f.write(json.dumps(training_log) + '\n')
```

### 🚀 **Ready to Train!**

Your document classifier is ready for training. Start with the sample data and gradually add your own examples to improve accuracy for your specific use case.

**Next Steps:**
1. Create your training CSV file
2. Run the training command
3. Test with your documents
4. Iterate and improve! 