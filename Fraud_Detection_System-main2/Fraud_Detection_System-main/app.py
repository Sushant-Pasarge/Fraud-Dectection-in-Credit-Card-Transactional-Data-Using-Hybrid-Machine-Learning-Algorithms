import time, random, base64
from datetime import datetime, timedelta
from alerts import send_twilio_alert

import streamlit as st
import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# -------------------------
# Load models & preprocessing
# -------------------------
svm_model = joblib.load("svm_model.jb")
lr_model = joblib.load("logistic_model.jb")
scaler = joblib.load("scaler.jb")
pca = joblib.load("pca.jb")

knn_model = joblib.load("knn_model.jb")
nb_model = joblib.load("naive_bayes_model.jb")

# -------------------------
# Alert Helpers (sound, Twilio only)
# -------------------------

# tiny beep wav (440 Hz, ~0.2s) – embedded so no extra file needed
_BEEP_WAV_BASE64 = (
    "UklGRiQAAABXQVZFZm10IBAAAAABAAEAESsAACJWAAACABAAZGF0YQwAAAAA"
    "AAAAAP8AAP7//v7//v7//v7//v7//v7//v7//v7//v7//v7//gAAAP///wAA"
    "AP///wAAAP///wAAAP///wAAAP///wAAAP///wAA"
)

def play_beep():
    wav = base64.b64decode(_BEEP_WAV_BASE64)
    st.audio(wav, format="audio/wav", start_time=0)

def send_twilio_alert(msg: str) -> bool:
    """
    Configure in .streamlit/secrets.toml:
    [twilio]
    account_sid="ACxxxx"
    auth_token="xxxxxxxx"
    from_whatsapp="+14155238886"    # Twilio sandbox WhatsApp or SMS number
    to_whatsapp="+91XXXXXXXXXX"     # your number (WhatsApp) OR set from_sms/to_sms
    """
    try:
        cfg = st.secrets.get("twilio", None)
        if not cfg:
            return False
        from twilio.rest import Client
        client = Client(cfg["account_sid"], cfg["auth_token"])

        if "to_whatsapp" in cfg and "from_whatsapp" in cfg:
            client.messages.create(
                body=msg,
                from_=f"whatsapp:{cfg['from_whatsapp']}",
                to=f"whatsapp:{cfg['to_whatsapp']}",
            )
        elif "to_sms" in cfg and "from_sms" in cfg:
            client.messages.create(
                body=msg,
                from_=cfg["from_sms"],
                to=cfg["to_sms"],
            )
        else:
            return False
        return True
    except Exception as e:
        st.error(f"Twilio alert failed: {e}")
        return False

# -------------------------
# Sidebar Navigation
# -------------------------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio(
    "Choose Page:",
    ["🔍 Fraud Detection", "💳 Manual Credit Card Input", "📊 Model Evaluation", "📈 Model Comparison", "⚡ Real-Time Simulation"]
)

# -------------------------
# PAGE 1: FRAUD DETECTION
# -------------------------
if page == "🔍 Fraud Detection":
    st.title("💳 Hybrid Fraud Detection System (SVM + Logistic Regression)")

    uploaded_file = st.file_uploader("Upload transaction CSV", type=["csv"])

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.write("### Uploaded Data Sample")
        st.dataframe(data.head())

        required_features = [col for col in data.columns if col not in ["Class"]]
        X = data[required_features]

        # ✅ Align features
        X = X.reindex(columns=scaler.feature_names_in_, fill_value=0)

        # Preprocess
        X_scaled = scaler.transform(X)
        X_pca = pca.transform(X_scaled)

        # Predictions
        svm_pred = svm_model.predict(X_pca)
        lr_pred = lr_model.predict(X_pca)
        knn_pred = knn_model.predict(X_pca)
        nb_pred = nb_model.predict(X_pca)

        # Hybrid Voting (SVM + LR)
        final_pred = [1 if (svm_pred[i] + lr_pred[i]) >= 1 else 0 for i in range(len(svm_pred))]

        data["Prediction"] = final_pred
        st.write("### Prediction Results")
        st.dataframe(data[["Time", "Amount", "Prediction"]])

        fraud_count = sum(data["Prediction"])
        st.warning(f"⚠️ {fraud_count} transactions flagged as FRAUD.")
        st.success(f"✅ {len(data) - fraud_count} transactions are SAFE.")

# -------------------------
# PAGE 2: MANUAL CREDIT CARD INPUT
# -------------------------
elif page == "💳 Manual Credit Card Input":
    st.title("💳 Manual Credit Card Transaction Input")
    st.write("Enter transaction details to check for fraud:")
    
    # Create input form
    with st.form("transaction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            time_input = st.number_input("Time (seconds from first transaction)", min_value=0.0, value=0.0)
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0, step=0.01)
            
        with col2:
            st.write("**PCA Features (V1-V28)**")
            st.write("*Leave as 0.0 for typical transaction or adjust based on transaction characteristics*")
        
        # Create input fields for V1-V28 features in a more compact layout
        v_features = {}
        cols = st.columns(4)
        for i in range(1, 29):
            col_idx = (i-1) % 4
            with cols[col_idx]:
                v_features[f"V{i}"] = st.number_input(f"V{i}", value=0.0, step=0.1, format="%.3f")
        
        submitted = st.form_submit_button("Check for Fraud")
        
        if submitted:
            # Create transaction data
            transaction_data = {
                "Time": [time_input],
                "Amount": [amount]
            }
            
            # Add V1-V28 features
            for i in range(1, 29):
                transaction_data[f"V{i}"] = [v_features[f"V{i}"]]
            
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
            knn_pred = knn_model.predict(X_pca)[0]
            nb_pred = nb_model.predict(X_pca)[0]
            
            # Hybrid prediction (SVM + LR)
            hybrid_pred = 1 if (svm_pred + lr_pred) >= 1 else 0
            
            # Get prediction probabilities
            svm_prob = svm_model.decision_function(X_pca)[0]
            lr_prob = lr_model.predict_proba(X_pca)[0][1]
            
            # Display results
            st.write("### 🔍 Fraud Detection Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Transaction Amount", f"${amount:,.2f}")
            with col2:
                if hybrid_pred == 1:
                    st.error("🚨 FRAUD DETECTED")
                else:
                    st.success("✅ LEGITIMATE")
            with col3:
                st.metric("Fraud Probability", f"{lr_prob:.1%}")
            
            # Model predictions breakdown
            st.write("### Model Predictions Breakdown")
            results_df = pd.DataFrame({
                "Model": ["SVM", "Logistic Regression", "KNN", "Naive Bayes", "Hybrid (SVM+LR)"],
                "Prediction": ["Fraud" if svm_pred else "Legitimate",
                              "Fraud" if lr_pred else "Legitimate",
                              "Fraud" if knn_pred else "Legitimate",
                              "Fraud" if nb_pred else "Legitimate",
                              "Fraud" if hybrid_pred else "Legitimate"]
            })
            st.dataframe(results_df, use_container_width=True)
            
            # Alert if fraud detected
            if hybrid_pred == 1:
                st.toast("🚨 Fraud Alert!", icon="⚠️")
                play_beep()
    
    # Information section
    with st.expander("📊 Understanding the Features"):
        st.write("""
        **Time**: Time elapsed since the first transaction in the dataset (in seconds)
        
        **Amount**: Transaction amount in dollars
        
        **V1-V28**: These are the result of PCA (Principal Component Analysis) transformation 
        applied to the original credit card features for privacy protection. 
        
        - Most legitimate transactions have V1-V28 values close to 0
        - Unusual patterns in these values may indicate fraudulent activity
        - You can experiment with different values to see how they affect the prediction
        
        **Models Used**:
        - **SVM**: Support Vector Machine
        - **Logistic Regression**: Statistical classification model
        - **KNN**: K-Nearest Neighbors
        - **Naive Bayes**: Probabilistic classifier
        - **Hybrid**: Combines SVM and Logistic Regression for final decision
        """)

# -------------------------
# PAGE 3: MODEL EVALUATION
# -------------------------
elif page == "📊 Model Evaluation":
    st.title("📊 Model Evaluation (Hybrid: SVM + LR)")

    uploaded_file = st.file_uploader("Upload Test Dataset (with Class column)", type=["csv"], key="eval")

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.write("### Uploaded Test Data Sample")
        st.dataframe(data.head())

        if "Class" not in data.columns:
            st.error("❌ Test CSV must contain a 'Class' column for evaluation.")
        else:
            X = data.drop("Class", axis=1)
            y_true = data["Class"]

            # ✅ Align features
            X = X.reindex(columns=scaler.feature_names_in_, fill_value=0)

            # Preprocess
            X_scaled = scaler.transform(X)
            X_pca = pca.transform(X_scaled)

            # Predictions
            svm_pred = svm_model.predict(X_pca)
            lr_pred = lr_model.predict(X_pca)
            hybrid_pred = [1 if (svm_pred[i] + lr_pred[i]) >= 1 else 0 for i in range(len(svm_pred))]

            # Metrics
            acc = accuracy_score(y_true, hybrid_pred)
            prec = precision_score(y_true, hybrid_pred, zero_division=0)
            rec = recall_score(y_true, hybrid_pred, zero_division=0)
            f1 = f1_score(y_true, hybrid_pred, zero_division=0)

            st.subheader("📈 Performance Metrics")
            st.write(f"**Accuracy:** {acc:.4f}")
            st.write(f"**Precision:** {prec:.4f}")
            st.write(f"**Recall:** {rec:.4f}")
            st.write(f"**F1-score:** {f1:.4f}")

            # Confusion Matrix
            st.subheader("📉 Confusion Matrix")
            cm = confusion_matrix(y_true, hybrid_pred)
            st.write(cm)

            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
                        xticklabels=["Normal", "Fraud"],
                        yticklabels=["Normal", "Fraud"], ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Hybrid Model - Confusion Matrix")
            st.pyplot(fig)

# -------------------------
# PAGE 3: MODEL COMPARISON
# -------------------------
elif page == "📈 Model Comparison":
    st.title("📈 Model Comparison (SVM, LR, Hybrid, KNN, Naïve Bayes)")

    uploaded_file = st.file_uploader("Upload Test Dataset (with Class column)", type=["csv"], key="compare")

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.write("### Uploaded Test Data Sample")
        st.dataframe(data.head())

        if "Class" not in data.columns:
            st.error("❌ Test CSV must contain a 'Class' column for evaluation.")
        else:
            # ✅ Auto-sample if dataset is too big
            if len(data) > 20000:
                st.info("⚡ Large dataset detected → sampling for faster comparison.")
                fraud = data[data["Class"] == 1]
                normal = data[data["Class"] == 0].sample(n=10000, random_state=42)
                data = pd.concat([fraud, normal]).sample(frac=1, random_state=42)

            X = data.drop("Class", axis=1)
            y_true = data["Class"]

            # ✅ Align features
            X = X.reindex(columns=scaler.feature_names_in_, fill_value=0)

            # Preprocess
            X_scaled = scaler.transform(X)
            X_pca = pca.transform(X_scaled)

            # --- Model Predictions ---
            svm_pred = svm_model.predict(X_pca)
            lr_pred = lr_model.predict(X_pca)
            hybrid_pred = [1 if (svm_pred[i] + lr_pred[i]) >= 1 else 0 for i in range(len(svm_pred))]

            knn_pred = knn_model.predict(X_pca)
            nb_pred = nb_model.predict(X_pca)

            # --- Collect Metrics ---
            models = ["SVM", "Logistic Regression", "Hybrid (SVM+LR)", "KNN", "Naïve Bayes"]
            preds = [svm_pred, lr_pred, hybrid_pred, knn_pred, nb_pred]

            metrics = {"Model": [], "Accuracy": [], "Precision": [], "Recall": [], "F1-score": []}
            for name, pred in zip(models, preds):
                metrics["Model"].append(name)
                metrics["Accuracy"].append(accuracy_score(y_true, pred))
                metrics["Precision"].append(precision_score(y_true, pred, zero_division=0))
                metrics["Recall"].append(recall_score(y_true, pred, zero_division=0))
                metrics["F1-score"].append(f1_score(y_true, pred, zero_division=0))

            results_df = pd.DataFrame(metrics)
            st.write("### 📊 Model Performance Comparison")
            st.dataframe(results_df)

            # --- Bar Plots ---
            for metric in ["Accuracy", "Precision", "Recall", "F1-score"]:
                fig, ax = plt.subplots()
                sns.barplot(x="Model", y=metric, data=results_df, ax=ax, palette="Set2")
                ax.set_title(f"{metric} Comparison")
                ax.set_ylim(0, 1)
                st.pyplot(fig)

# -------------------------
# PAGE 4: REAL-TIME SIMULATION
# -------------------------
elif page == "⚡ Real-Time Simulation":
    st.title("⚡ Real-Time Fraud Detection Simulation")

    # --- Controls ---
    colA, colB, colC, colD = st.columns(4)
    with colA:
        delay_min = st.number_input("Min delay (sec)", 0.1, 10.0, 0.5, 0.1)
    with colB:
        delay_max = st.number_input("Max delay (sec)", 0.1, 10.0, 1.5, 0.1)
    with colC:
        alert_sound = st.checkbox("🔉 Sound alert", True)
    with colD:
        alert_rate_s = st.number_input("Alert cool-down (sec)", 0, 600, 15, 5)

    st.markdown("---")
    st.info("Streaming transactions from **creditcard.csv**. Toggle WhatsApp/SMS below if configured in secrets.")

    # Optional channel (Twilio only)
    twilio_enabled = st.checkbox("💬 WhatsApp/SMS (Twilio)", False)

    # Load data
    data = pd.read_csv("creditcard.csv")
    required_features = [c for c in data.columns if c != "Class"]

    fraud_count = 0
    legit_count = 0
    fraud_trend, total_trend = [], []

    last_alert_time = datetime.min  # for rate-limit

    # live placeholders
    header_ph = st.empty()
    row_ph = st.empty()
    kpi = st.columns(3)
    chart_bar_ph = st.empty()
    chart_line_ph = st.empty()
    chart_pie_ph = st.empty()

    # shuffle lightly so demo feels live (but deterministic)
    data = data.sample(frac=1.0, random_state=42).reset_index(drop=True)

    for i, row in data.iterrows():
        X = pd.DataFrame([row[required_features]])
        X = X.reindex(columns=scaler.feature_names_in_, fill_value=0)
        X_scaled = scaler.transform(X)
        X_pca = pca.transform(X_scaled)

        pred = int(svm_model.predict(X_pca)[0])
        is_fraud = pred == 1

        fraud_count += 1 if is_fraud else 0
        legit_count += 0 if is_fraud else 1

        fraud_trend.append(fraud_count)
        total_trend.append(i + 1)

        # --- UI updates ---
        with header_ph.container():
            st.subheader(f"Transaction #{i+1}")
        with row_ph.container():
            st.write(dict(row))

        # kpi[0].metric("Fraudulent", fraud_count)
        # kpi[1].metric("Legit", legit_count)
        # fraud_pct = (fraud_count / max(1, fraud_count + legit_count)) * 100
        # kpi[2].metric("Fraud %", f"{fraud_pct:.2f}%")

        # Alerts (toast + Twilio only), rate-limited
        now = datetime.now()
        if is_fraud:
            st.toast("🚨 Fraud detected!", icon="⚠️")
            if alert_sound:
                play_beep()
            if (now - last_alert_time) >= timedelta(seconds=int(alert_rate_s)):
                if twilio_enabled:
                    send_twilio_alert(
                        f"Fraud alert: txn #{i+1}, Amount={row.get('Amount','N/A')}, Time={row.get('Time','N/A')}"
                    )
                last_alert_time = now

        # ---- Chart 1: Fraud vs Legit (Bar) ----
        fig1, ax1 = plt.subplots()
        sns.barplot(x=["Legit", "Fraud"], y=[legit_count, fraud_count], ax=ax1, palette="Set2")
        ax1.set_title("Fraud vs Legit Count")
        ax1.set_ylim(0, max(1, max(legit_count, fraud_count)))
        chart_bar_ph.pyplot(fig1)

        # ---- Chart 2: Trend (Line) ----
        fig2, ax2 = plt.subplots()
        ax2.plot(total_trend, fraud_trend, label="Fraud Count")
        ax2.plot(total_trend, total_trend, label="Total Transactions")
        ax2.set_title("Fraud Trend Over Time")
        ax2.set_xlabel("Transactions")
        ax2.set_ylabel("Count")
        ax2.legend()
        chart_line_ph.pyplot(fig2)

        # ---- Chart 3: Percentage (Pie) ----
        fig3, ax3 = plt.subplots()
        ax3.pie([legit_count, fraud_count], labels=["Legit", "Fraud"], autopct="%1.1f%%")
        ax3.set_title("Fraud vs Legit %")
        chart_pie_ph.pyplot(fig3)

        time.sleep(random.uniform(float(delay_min), float(delay_max)))
