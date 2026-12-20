# Fraud & AML GenAI Assistant

An end-to-end fraud investigation application combining machine learning, RAG, and generative AI to support transaction risk analysis and analyst review.

## Live Demo

[Open the Streamlit App](https://fraud-aml-genai-assistant-gj2qrsf22d5n9xetf5yr3r.streamlit.app)

## Key Features

- Batch fraud scoring for large transaction datasets
- HIGH, MEDIUM, and LOW risk classification
- Prioritized fraud alerts
- RAG-based AML guidance retrieval
- Gemini-powered AI Analyst Assessment
- Inference monitoring
- Docker + GitHub Actions CI/CD
- GHCR container image publishing
- Public deployment on Streamlit Cloud

## Model Performance

Random Forest:
- Precision: 0.97
- Recall: 0.73
- F1-score: 0.83
- PR-AUC: 0.79

Tested on more than 200,000 transactions in a single batch.

## Application Preview

![Fraud & AML GenAI Assistant](assets/fraud-aml-dashboard.png)

## Tech Stack

Python | Pandas | Scikit-learn | Sentence Transformers | Gemini API | Streamlit | Docker | GitHub Actions | GHCR

## Notes

- The model uses the Credit Card Fraud Detection dataset schema.
- AML guidance is contextual and not evidence of suspicious activity.
- Final investigation decisions remain human-reviewed.



## Application Preview

![Fraud & AML GenAI Assistant Dashboard](assets/fraud-aml-dashboard.png)



