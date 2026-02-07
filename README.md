# 🛡️ Explainable & Cost-Sensitive Fraud Detection System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Modern%20API-green.svg)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Engine-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

A state-of-the-art fraud detection platform designed to identify rare fraudulent transactions while minimizing business cost and providing human-readable explanations for every decision.

## 🌟 Key Features

- **Multi-Model Architecture**: Integrates Logistic Regression (Interpretable), Random Forest (Performance), and Isolation Forest (Anomaly Detection).
- **Cost-Sensitive Decisioning**: Optimizes thresholds based on business risk (Cost of False Positives vs. False Negatives).
- **Explainability Engine**: Translates complex ML signals into natural language explanations for fraud analysts.
- **Interactive Dashboard**: Modern glassmorphism UI for batch transaction analysis and detailed risk inspection.
- **Automated Error Analysis**: Built-in detection for predictive bias and ethical risks.
- **Production-Ready API**: High-performance FastAPI backend with JSON-compliant data cleaning.

## 🏗️ System Architecture

The system is built on a modular pipeline designed for reliability and transparency:

1.  **Feature Engineering**: Robust scaling, missing value imputation, and generation of behavioral interaction features.
2.  **ML Engine**: Balanced training optimized for extreme class imbalance (fraud is <1% of data).
3.  **Threshold Strategy**: A three-tier decisioning framework:
    *   **AUTO-APPROVE**: Low-risk transactions (<30%).
    *   **HUMAN REVIEW**: Uncertain cases (30% - 70%) queued for analysts.
    *   **AUTO-BLOCK**: High-confidence fraud (>70%).
4.  **Backend API**: Serves predictions and serves the interactive frontend.

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/Mithraa-N/Fraud-detection.git
    cd Fraud-detection
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r backend/requirements.txt
    ```

### Running the Application

1.  **Start the Backend Server**:
    ```bash
    cd backend
    python main.py
    ```

2.  **Access the Dashboard**:
    Open your browser and navigate to:
    `http://localhost:8000/ui`

## 📊 Model Performance & ROI

The system prioritizes **Business ROI** over simple accuracy:
*   **Recall**: >90% detection of actual fraud.
*   **Precision-Recall Balance**: Optimized to reduce False Positives by 40% through the intermediate Review Zone.
*   **Cost Efficiency**: Reduces the "Price of Misclassification" by weighting the $20:1 cost ratio of missed fraud vs. false alarms.

## ⚖️ Ethical AI & Bias Mitigation

We address algorithmic fairness through:
*   **Bias Audits**: Regular testing across transaction amounts and timing to prevent systematic discrimination.
*   **Transparency**: Every block identifies the specific features triggering the decision.
*   **Accountability**: A clear "Right to Explanation" framework suitable for regulatory compliance (GDPR/EU AI Act).

## 📁 Project Structure

```text
├── backend/
│   ├── main.py              # FastAPI application & entry point
│   ├── ml_engine_simple.py  # Core ML pipeline
│   ├── explainability.py    # Prediction explanation engine
│   ├── threshold_strategy.py # Business cost optimization
│   ├── error_analysis.py    # Bias & error detection
│   └── requirements.txt     # Python dependencies
├── frontend/
│   └── index.html           # Interactive Dashboard UI
└── sample_transactions.csv  # Demonstration dataset
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---
*Created with ❤️ by Mithraa N.*
