import pandas as pd
import numpy as np
import os

def generate_sample_csv(path="sample_transactions.csv"):
    np.random.seed(42)
    n_samples = 500
    data = {
        'amount': np.random.exponential(scale=100, size=n_samples),
        'time_of_day': np.random.randint(0, 24, size=n_samples),
        'distance_from_home': np.random.normal(loc=10, scale=20, size=n_samples).clip(0),
        'previous_failed_attempts': np.random.poisson(lam=0.1, size=n_samples),
        'merchant_risk_score': np.random.uniform(0, 1, size=n_samples),
        'is_international': np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1]),
    }
    df = pd.DataFrame(data)
    
    # Simple rule for labels
    fraud_prob = (
        (df['amount'] > 500).astype(int) * 0.3 +
        (df['is_international'] == 1).astype(int) * 0.4 +
        (df['distance_from_home'] > 50).astype(int) * 0.3
    )
    df['is_fraud'] = (fraud_prob + np.random.normal(0, 0.1, n_samples) > 0.7).astype(int)
    
    # Add missing values
    df.loc[df.sample(frac=0.05).index, 'amount'] = np.nan
    
    df.to_csv(path, index=False)
    print(f"Sample data generated at {path}")

if __name__ == "__main__":
    generate_sample_csv()
