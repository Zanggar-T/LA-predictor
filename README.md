![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikit-learn)
![Gradio](https://img.shields.io/badge/Gradio-4.0-purple)
![License](https://img.shields.io/badge/License-MIT-green)



#  LA Predictor

A machine learning web app that predicts whether a loan application will be **approved or denied**, based on applicant financial data.

## What it does

- Takes 6 inputs: age, income, loan amount, credit history, late payments, debt-to-income ratio
- Uses a **Random Forest** classifier trained on 1,000 synthetic applicant records
- Outputs: decision (Approved / Denied) + confidence percentage

## Tech Stack

- **Model**: `RandomForestClassifier` (scikit-learn) — ~91% accuracy on test set
- **UI**: [Gradio](https://gradio.app/)
- **Data**: Synthetically generated with realistic financial distributions

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/loan-approval-predictor
cd loan-approval-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
python app.py
```

Then open [http://localhost:7860](http://localhost:7860) in your browser.

## 🤗 Live Demo

👉 [Try it on Hugging Face Spaces](https://huggingface.co/spaces/YOUR_USERNAME/loan-approval-predictor)

## Project Structure

```
├── app.py            # Main application (model + Gradio UI)
├── requirements.txt  # Python dependencies
└── README.md
```

## Example Inputs

| Profile | Age | Income | Loan | Credit Hist | Late Payments | DTI |
|---------|-----|--------|------|-------------|---------------|-----|
| ✅ Low risk | 45 | $95,000 | $10,000 | 12 yrs | 0 | 0.15 |
| ❌ High risk | 24 | $18,000 | $20,000 | 1 yr | 7 | 0.68 |

## License

MIT
