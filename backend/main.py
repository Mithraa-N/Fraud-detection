from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
import io
import os
import math
from ml_engine_simple import FraudDetectionSystem
import json

def clean_data(obj):
    """Recursively replace NaN/Inf with 0/appropriate values for JSON compliance."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    elif isinstance(obj, dict):
        return {k: clean_data(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_data(v) for v in obj]
    return obj

# Helper functions for explanations

def generate_factors(row_dict: dict, risk_score: float) -> list:
    """Generate explanation factors for a transaction."""
    factors = []
    
    # Check amount
    amount = row_dict.get('Amount', row_dict.get('amount', 0))
    if amount > 500:
        factors.append({
            'feature': 'Amount',
            'value': f'${amount:.2f}',
            'direction': 'increases',
            'explanation': 'Large transaction amounts are associated with higher fraud risk.'
        })
    elif amount < 20:
        factors.append({
            'feature': 'Amount',
            'value': f'${amount:.2f}',
            'direction': 'decreases',
            'explanation': 'Small transaction amounts are typically lower risk.'
        })
    
    # Check V features for anomalies
    v_features = [(k, v) for k, v in row_dict.items() if k.startswith('V') and isinstance(v, (int, float))]
    for name, value in sorted(v_features, key=lambda x: abs(x[1]), reverse=True)[:3]:
        if abs(value) > 2:
            factors.append({
                'feature': name,
                'value': f'{value:.2f}',
                'direction': 'increases' if value < 0 else 'decreases',
                'explanation': f'Behavioral pattern {name[1:]} shows unusual activity.'
            })
    
    # If high risk but few factors, add general factor
    if risk_score > 0.7 and len(factors) < 2:
        factors.insert(0, {
            'feature': 'Risk Pattern',
            'value': f'{risk_score*100:.0f}%',
            'direction': 'increases',
            'explanation': 'Multiple subtle risk indicators combine to elevate overall risk.'
        })
    
    # If low risk, add reassuring factor
    if risk_score < 0.3 and len(factors) == 0:
        factors.append({
            'feature': 'Transaction Pattern',
            'value': 'Normal',
            'direction': 'decreases',
            'explanation': 'Transaction follows expected patterns for legitimate activity.'
        })
    
    return factors[:5]  # Limit to 5 factors

def get_recommendations(category: str) -> list:
    """Get recommendations based on risk category."""
    if category == 'HIGH_RISK':
        return [
            'Block this transaction immediately',
            'Contact cardholder to verify transaction',
            'Check for related suspicious activity',
            'Document investigation findings'
        ]
    elif category == 'REVIEW':
        return [
            'Review transaction within 4 hours',
            'Compare with customer transaction history',
            'Check for recent account changes',
            'Make decision based on full context'
        ]
    else:
        return [
            'Approve transaction',
            'Log for routine monitoring',
            'No immediate action required'
        ]


app = FastAPI(title="Fraud Detection API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instance of the system
system = FraudDetectionSystem()

class Transaction(BaseModel):
    data: dict

@app.get("/")
async def root():
    return {"message": "Fraud Detection API is running"}

@app.post("/train")
async def train_model(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Check for valid target column
        valid_targets = ['Class', 'is_fraud', 'fraud', 'label', 'target']
        has_target = any(col in df.columns for col in valid_targets)
        
        if not has_target:
            raise HTTPException(status_code=400, detail=f"Dataset must contain one of these target columns: {valid_targets}")
        
        result = system.train(df)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
async def predict_transaction(transaction: Transaction):
    if system.model is None:
        # Auto-train with synthetic data if not trained
        df = system.create_synthetic_data()
        system.train(df)
    
    try:
        result = system.predict(transaction.data)
        return clean_data(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch-predict")
async def batch_predict(file: UploadFile = File(...)):
    if system.model is None:
        # Train with synthetic data if no model loaded
        df_synthetic = system.create_synthetic_data()
        system.train(df_synthetic)
        
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Remove target column if present for prediction
        target_cols = ['Class', 'is_fraud', 'fraud', 'label', 'target']
        for col in target_cols:
            if col in df.columns:
                df = df.drop(columns=[col])
        
        results = []
        # Process in batches for large files
        batch_size = 100
        total = len(df)
        
        for start_idx in range(0, min(total, 500), batch_size):  # Limit to 500 for demo
            end_idx = min(start_idx + batch_size, total)
            batch = df.iloc[start_idx:end_idx]
            
            for idx, row in batch.iterrows():
                row_dict = row.to_dict()
                res = system.predict(row_dict)
                res['transaction_id'] = f"TX-{idx:06d}"
                
                # Include original transaction data
                res['Amount'] = row_dict.get('Amount', row_dict.get('amount', 0))
                res['Time'] = row_dict.get('Time', row_dict.get('time', 0))
                
                # Generate explanation data
                res['explanation'] = {
                    'top_factors': generate_factors(row_dict, res['risk_score']),
                    'recommendations': get_recommendations(res['category'])
                }
                
                results.append(clean_data(res))
            
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sample-data")
async def get_sample():
    df = system.create_synthetic_data(n_samples=100)
    return df.to_dict(orient="records")

@app.get("/model-status")
async def model_status():
    if system.model is None:
        return {"trained": False, "message": "No model loaded. Upload a dataset to train."}
    return {
        "trained": True,
        "features": system.feature_names,
        "target_column": system.target_column
    }

@app.get("/ui")
async def serve_ui():
    ui_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    if os.path.exists(ui_path):
        return FileResponse(ui_path)
    return {"error": "Frontend not found"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
