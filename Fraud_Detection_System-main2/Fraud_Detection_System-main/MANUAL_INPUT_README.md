# Manual Credit Card Input Feature

This fraud detection system now includes a manual credit card input feature that allows you to test individual transactions for fraud detection.

## How to Use

### 1. Web Interface (Streamlit App)

Run the Streamlit application:
```bash
streamlit run app.py
```

Navigate to the "💳 Manual Credit Card Input" page from the sidebar.

#### Input Fields:

**Basic Transaction Information:**
- **Time**: Time elapsed since the first transaction in the dataset (in seconds)
- **Amount**: Transaction amount in US dollars

**PCA Features (V1-V28):**
- These are anonymized features resulting from PCA transformation
- For typical transactions, leave these as 0.0
- Adjust these values to simulate different transaction patterns

#### Understanding the Results:

The system will show:
- **Fraud Detection Result**: Whether the transaction is flagged as fraud or legitimate
- **Fraud Probability**: Percentage likelihood of fraud
- **Model Breakdown**: Individual predictions from each model (SVM, Logistic Regression, KNN, Naive Bayes, and Hybrid)

### 2. Programmatic Usage

Use the `manual_input_example.py` script as a reference:

```python
from manual_input_example import predict_fraud

# Simple transaction
result = predict_fraud(time=100.0, amount=50.0)
print(f"Fraud detected: {result['is_fraud']}")
print(f"Fraud probability: {result['fraud_probability']:.2%}")

# Transaction with custom V features
custom_features = {"V1": -2.5, "V2": 3.2, "V3": -1.8}
result = predict_fraud(time=200.0, amount=1000.0, v_features=custom_features)
```

## Feature Explanation

### Time
- Represents seconds elapsed since the first transaction in the dataset
- Helps capture temporal patterns in fraud

### Amount
- Transaction amount in USD
- Higher amounts may have different fraud patterns

### V1-V28 Features
These are the result of Principal Component Analysis (PCA) applied to the original credit card features:
- **Privacy Protection**: Original sensitive features are transformed to protect customer privacy
- **Dimensionality Reduction**: 28 components capture the most important variance in the data
- **Typical Values**: Most legitimate transactions have values close to 0
- **Fraud Indicators**: Unusual patterns in these values may indicate fraudulent activity

## Model Information

The system uses multiple machine learning models:

1. **SVM (Support Vector Machine)**: Finds optimal decision boundaries
2. **Logistic Regression**: Statistical classification with probability outputs
3. **KNN (K-Nearest Neighbors)**: Classification based on similar transactions
4. **Naive Bayes**: Probabilistic classifier assuming feature independence
5. **Hybrid Model**: Combines SVM and Logistic Regression for final decision

## Example Scenarios

### Legitimate Transaction
```
Time: 100 seconds
Amount: $50.00
V1-V28: All close to 0.0
Expected Result: Legitimate
```

### Potentially Fraudulent Transaction
```
Time: 86400 seconds (late night)
Amount: $5000.00
V1: -3.2, V2: 2.8, V4: -2.1 (unusual patterns)
Expected Result: May be flagged as fraud
```

## Tips for Testing

1. **Start Simple**: Begin with typical amounts ($10-$500) and default V features
2. **Test High Amounts**: Try larger transactions ($1000+) to see fraud sensitivity
3. **Experiment with V Features**: Adjust V1-V28 values (try ranges from -5 to +5)
4. **Time Patterns**: Test different times to see temporal effects
5. **Combine Factors**: Mix unusual amounts with unusual V features

## Alerts

When fraud is detected:
- Visual alert appears on screen
- Audio beep plays (if enabled)
- Detailed breakdown shows which models flagged the transaction

## Technical Notes

- The system uses the same preprocessing pipeline as the training data
- All features are standardized using the original training data statistics
- PCA transformation maintains the same dimensionality as training
- The hybrid model requires at least one of SVM or Logistic Regression to flag fraud