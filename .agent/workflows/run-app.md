---
description: Run the Fraud Detection Application
---

# Running the Fraud Detection Application

## Prerequisites
Make sure you have Python installed with the required packages.

## Steps

1. Install dependencies (first time only):
// turbo
```powershell
pip install fastapi uvicorn pandas numpy scikit-learn python-multipart
```

2. Start the backend server:
// turbo
```powershell
cd c:\Users\HP\Desktop\KILLER\backend; python main.py
```

3. Open the frontend in your browser:
   - Navigate to `http://localhost:8000/ui` in your browser
   - Or open the file directly: `c:\Users\HP\Desktop\KILLER\frontend\index.html`

4. Upload your dataset:
   - Drag and drop `C:\Users\HP\Documents\creditcard.csv` onto the upload zone
   - The system will train on the data and show transaction analysis

## Notes
- The backend runs on port 8000
- The frontend connects to the backend API automatically
- First upload trains the model, subsequent predictions use the trained model
