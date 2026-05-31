import gradio as gr
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# 1. GENERATE SYNTHETIC DATA & TRAIN MODEL
# ──────────────────────────────────────────────
np.random.seed(42)
n = 1000

age             = np.random.randint(22, 65, n)
income          = np.random.randint(15_000, 150_000, n)
loan_amount     = np.random.randint(1_000, 50_000, n)
credit_history  = np.random.randint(0, 10, n)          # years of credit history
num_late_payments = np.random.randint(0, 10, n)
debt_to_income  = np.round(np.random.uniform(0.05, 0.75, n), 2)

# Realistic label logic
score = (
    0.3  * (income / 150_000) +
    0.25 * (credit_history / 10) -
    0.25 * (num_late_payments / 10) -
    0.2  * debt_to_income +
    np.random.normal(0, 0.05, n)
)
approved = (score > 0.35).astype(int)

df = pd.DataFrame({
    "age": age,
    "income": income,
    "loan_amount": loan_amount,
    "credit_history": credit_history,
    "num_late_payments": num_late_payments,
    "debt_to_income": debt_to_income,
    "approved": approved,
})

X = df.drop("approved", axis=1)
y = df["approved"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)

model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
model.fit(X_train_sc, y_train)

X_test_sc = scaler.transform(X_test)
accuracy = round(model.score(X_test_sc, y_test) * 100, 1)

# ──────────────────────────────────────────────
# 2. PREDICTION FUNCTION
# ──────────────────────────────────────────────
def predict_loan(age, income, loan_amount, credit_history, num_late_payments, debt_to_income):
    features = np.array([[age, income, loan_amount, credit_history, num_late_payments, debt_to_income]])
    features_sc = scaler.transform(features)
    prediction = model.predict(features_sc)[0]
    proba = model.predict_proba(features_sc)[0]

    label = "✅ APPROVED" if prediction == 1 else "❌ DENIED"
    confidence = round(max(proba) * 100, 1)

    approve_pct = round(proba[1] * 100, 1)
    deny_pct    = round(proba[0] * 100, 1)

    result = f"""
## {label}

| Metric | Value |
|--------|-------|
| Decision | {"Approved" if prediction == 1 else "Denied"} |
| Confidence | **{confidence}%** |
| Approval probability | {approve_pct}% |
| Denial probability | {deny_pct}% |

*Model accuracy on test set: {accuracy}%*
"""
    return result

# ──────────────────────────────────────────────
# 3. GRADIO UI
# ──────────────────────────────────────────────
css = """
.gradio-container { max-width: 860px !important; margin: auto; }
#title { text-align: center; margin-bottom: 4px; }
#subtitle { text-align: center; color: #6b7280; margin-bottom: 20px; }
#predict-btn { background: #1d4ed8 !important; color: white !important; font-size: 16px !important; }
#predict-btn:hover { background: #1e40af !important; }
"""

with gr.Blocks(css=css, title="Loan Approval Predictor") as demo:

    gr.Markdown("# 🏦 Loan Approval Predictor", elem_id="title")
    gr.Markdown(
        "Enter applicant details below to predict whether a loan will be **approved or denied**. "
        "Powered by a Random Forest model trained on 1,000 synthetic applicant records.",
        elem_id="subtitle"
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 👤 Applicant Information")
            age_input = gr.Slider(
                minimum=18, maximum=70, value=35, step=1,
                label="Age (years)"
            )
            income_input = gr.Number(
                value=55000, label="Annual Income ($)",
                minimum=10000, maximum=200000
            )
            loan_input = gr.Number(
                value=15000, label="Loan Amount Requested ($)",
                minimum=500, maximum=100000
            )

        with gr.Column(scale=1):
            gr.Markdown("### 📊 Credit Profile")
            credit_hist_input = gr.Slider(
                minimum=0, maximum=20, value=5, step=1,
                label="Credit History (years)"
            )
            late_pay_input = gr.Slider(
                minimum=0, maximum=15, value=1, step=1,
                label="Number of Late Payments"
            )
            dti_input = gr.Slider(
                minimum=0.0, maximum=1.0, value=0.30, step=0.01,
                label="Debt-to-Income Ratio (0 = 0%, 1 = 100%)"
            )

    predict_btn = gr.Button("🔍 Predict Loan Decision", elem_id="predict-btn", size="lg")

    output = gr.Markdown(label="Prediction Result")

    predict_btn.click(
        fn=predict_loan,
        inputs=[age_input, income_input, loan_input, credit_hist_input, late_pay_input, dti_input],
        outputs=output
    )

    gr.Markdown("---")
    gr.Markdown(
        "**Example — High-risk applicant:** Age 24 · Income $18,000 · Loan $20,000 · "
        "Credit history 1 yr · 7 late payments · DTI 0.68\n\n"
        "**Example — Low-risk applicant:** Age 45 · Income $95,000 · Loan $10,000 · "
        "Credit history 12 yrs · 0 late payments · DTI 0.15"
    )

if __name__ == "__main__":
    demo.launch()
