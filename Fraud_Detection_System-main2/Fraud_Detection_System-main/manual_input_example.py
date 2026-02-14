"""
Manual Credit Card Input Example
This script demonstrates how to use the manual input feature programmatically
"""

import pandas as pd
import joblib

# Load the trained models and preprocessors
svm_model = joblib.load("svm_model.jb")
lr_model = joblib.load("logistic_model.jb")
scaler = joblib.load("scaler.jb")
pca = joblib.load("pca.jb")

def predict_fraud(time=0.0, amount=100.0, v_features=None):
    """
    Predict fraud for a manual credit card transaction
    
    Args:
        time (float): Time in seconds from first transaction
        amount (float): Transaction amount
        v_features (dict): Dictionary with V1-V28 values, defaults to all zeros
    
    Returns:
        dict: Prediction results
    """
    
    # Default V features to zero if not provided
    if v_features is None:
        v_features = {f"V{i}": 0.0 for i in range(1, 29)}
    
    # Create transaction data
    transaction_data = {
        "Time": [time],
        "Amount": [amount]
    }
    
    # Add V1-V28 features
    for i in range(1, 29):
        transaction_data[f"V{i}"] = [v_features.get(f"V{i}", 0.0)]
    
    # Convert to DataFrame
    transaction_df = pd.DataFrame(transaction_data)
    
    # Align features with scaler
    X = transaction_df.reindex(columns=scaler.feature_names_in_, fill_value=0)
    
    # Preprocess
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)
    
    # Predictions
    svm_pred = svm_model.predict(X_pca)[0]
    lr_pred = lr_model.predict(X_pca)[0]
    
    # Hybrid prediction (SVM + LR)
    hybrid_pred = 1 if (svm_pred + lr_pred) >= 1 else 0
    
    # Get prediction probability
    lr_prob = lr_model.predict_proba(X_pca)[0][1]
    
    return {
        "is_fraud": bool(hybrid_pred),
        "fraud_probability": lr_prob,
        "svm_prediction": bool(svm_pred),
        "lr_prediction": bool(lr_pred),
        "transaction_amount": amount,
        "time": time
    }

# Example usage
if __name__ == "__main__":
    # Example 1: Normal transaction
    print("Example 1: Normal transaction")
    result1 = predict_fraud(time=100.0, amount=50.0)
    print(f"Fraud detected: {result1['is_fraud']}")
    print(f"Fraud probability: {result1['fraud_probability']:.2%}")
    print()
    
    # Example 2: High amount transaction
    print("Example 2: High amount transaction")
    result2 = predict_fraud(time=200.0, amount=5000.0)
    print(f"Fraud detected: {result2['is_fraud']}")
    print(f"Fraud probability: {result2['fraud_probability']:.2%}")
    print()
    
    # Example 3: Transaction with unusual V features
    print("Example 3: Transaction with unusual V features")
    unusual_features = {
        "V1": -2.5,
        "V2": 3.2,
        "V3": -1.8,
        "V4": 2.1
    }
    result3 = predict_fraud(time=300.0, amount=150.0, v_features=unusual_features)
    print(f"Fraud detected: {result3['is_fraud']}")
    print(f"Fraud probability: {result3['fraud_probability']:.2%}")