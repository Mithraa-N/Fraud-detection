import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import shap
import json

class FraudDetectionSystem:
    def __init__(self):
        self.model = None
        self.explainer = None
        self.feature_names = None
        self.pipeline = None
        self.target_column = None  # Dynamically detected

    def detect_target_column(self, df):
        """Detect the target column from the dataset."""
        possible_targets = ['Class', 'is_fraud', 'fraud', 'label', 'target']
        for col in possible_targets:
            if col in df.columns:
                return col
        raise ValueError("No target column found. Expected one of: Class, is_fraud, fraud, label, target")

    def create_synthetic_data(self, n_samples=1000):
        """Generates synthetic transaction data for demonstration."""
        np.random.seed(42)
        data = {
            'Amount': np.random.exponential(scale=100, size=n_samples),
            'Time': np.random.randint(0, 172800, size=n_samples),  # 2 days in seconds
            'V1': np.random.normal(0, 1, size=n_samples),
            'V2': np.random.normal(0, 1, size=n_samples),
            'V3': np.random.normal(0, 1, size=n_samples),
            'V4': np.random.normal(0, 1, size=n_samples),
            'V5': np.random.normal(0, 1, size=n_samples),
        }
        df = pd.DataFrame(data)
        
        # Create a basic fraud rule
        fraud_prob = (
            (df['Amount'] > 500).astype(int) * 0.3 +
            (df['V1'] < -2).astype(int) * 0.4 +
            (df['V3'] > 2).astype(int) * 0.3
        )
        df['Class'] = (fraud_prob + np.random.normal(0, 0.1, n_samples) > 0.7).astype(int)
        
        return df

    def train(self, df, max_samples=50000):
        """Trains the fraud detection model handling imbalance and missing values."""
        # Detect target column
        self.target_column = self.detect_target_column(df)
        
        # Convert target to int if it's a string
        df[self.target_column] = df[self.target_column].astype(int)
        
        # Sample if dataset is too large (for faster training)
        if len(df) > max_samples:
            # Stratified sampling to maintain class balance
            fraud_df = df[df[self.target_column] == 1]
            normal_df = df[df[self.target_column] == 0].sample(n=min(max_samples - len(fraud_df), len(df[df[self.target_column] == 0])), random_state=42)
            df = pd.concat([fraud_df, normal_df]).sample(frac=1, random_state=42).reset_index(drop=True)
        
        X = df.drop(self.target_column, axis=1)
        y = df[self.target_column]
        self.feature_names = X.columns.tolist()

        # Build pipeline with imblearn
        self.pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('smote', SMOTE(random_state=42, sampling_strategy='minority')),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
        ])

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        self.pipeline.fit(X_train, y_train)
        
        # Initialize SHAP explainer with a sample for speed
        X_sample = X_train.sample(n=min(100, len(X_train)), random_state=42)
        X_sample_transformed = self.pipeline.named_steps['imputer'].transform(X_sample)
        X_sample_transformed = self.pipeline.named_steps['scaler'].transform(X_sample_transformed)
        
        self.explainer = shap.TreeExplainer(self.pipeline.named_steps['classifier'])
        
        accuracy = self.pipeline.score(X_test, y_test)
        fraud_count = y.sum()
        normal_count = len(y) - fraud_count
        
        return {
            "status": "trained", 
            "accuracy": accuracy,
            "total_samples": len(df),
            "fraud_cases": int(fraud_count),
            "normal_cases": int(normal_count),
            "features": len(self.feature_names)
        }

    def predict(self, data_dict):
        """Predicts risk score and provides explanations."""
        df = pd.DataFrame([data_dict])
        
        # Ensure all columns are present
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = np.nan

        df = df[self.feature_names]

        # Get probability
        risk_score = self.pipeline.predict_proba(df)[0][1]
        
        # Classify into categories
        if risk_score < 0.3:
            category = "Normal"
        elif risk_score < 0.7:
            category = "Review"
        else:
            category = "High Risk"

        # Get SHAP values for explanation
        transformed_df = self.pipeline.named_steps['imputer'].transform(df)
        transformed_df = self.pipeline.named_steps['scaler'].transform(transformed_df)
        
        shap_values = self.explainer.shap_values(transformed_df)
        
        # Random Forest SHAP returns a list for each class. Class 1 is fraud.
        if isinstance(shap_values, list):
            shap_v = shap_values[1][0]
        else:
            shap_v = shap_values[0]

        # Generate human-readable explanations
        explanations = []
        feature_impacts = list(zip(self.feature_names, shap_v))
        feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
        
        for feature_name, val in feature_impacts[:5]:  # Top 5 most impactful features
            if abs(val) > 0.01:
                impact = "increases" if val > 0 else "decreases"
                feature_val = data_dict.get(feature_name, 'N/A')
                if isinstance(feature_val, float):
                    feature_val = f"{feature_val:.2f}"
                
                # Make explanations more human-readable for known features
                if feature_name == 'Amount':
                    explanations.append(f"Transaction amount (${feature_val}) {impact} fraud risk.")
                elif feature_name == 'Time':
                    hours = float(data_dict.get('Time', 0)) / 3600
                    explanations.append(f"Transaction timing ({hours:.1f}h from start) {impact} fraud risk.")
                elif feature_name.startswith('V'):
                    explanations.append(f"Pattern {feature_name} ({feature_val}) {impact} fraud risk.")
                else:
                    explanations.append(f"{feature_name} ({feature_val}) {impact} fraud risk.")

        # Filter SHAP values to only include top contributors for cleaner visualization
        top_shap = dict(sorted(
            zip(self.feature_names, shap_v.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:10])

        return {
            "risk_score": float(risk_score),
            "category": category,
            "explanations": explanations,
            "shap_values": top_shap,
            "amount": data_dict.get('Amount', 0),
            "time": data_dict.get('Time', 0)
        }

if __name__ == "__main__":
    system = FraudDetectionSystem()
    df = system.create_synthetic_data()
    print(system.train(df))
    sample = df.iloc[0].to_dict()
    del sample['Class']
    print(system.predict(sample))
