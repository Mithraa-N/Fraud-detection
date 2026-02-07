import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import json

class FraudDetectionSystem:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.imputer = None
        self.feature_names = None
        self.target_column = None

    def detect_target_column(self, df):
        """Detect the target column from the dataset."""
        possible_targets = ['Class', 'is_fraud', 'fraud', 'label', 'target']
        for col in possible_targets:
            if col in df.columns:
                return col
        raise ValueError("No target column found.")

    def create_synthetic_data(self, n_samples=2000):
        """Generates synthetic transaction data for demonstration."""
        np.random.seed(42)
        data = {
            'Amount': np.random.exponential(scale=100, size=n_samples),
            'Time': np.random.randint(0, 172800, size=n_samples),
            'V1': np.random.normal(0, 1, size=n_samples),
            'V2': np.random.normal(0, 1, size=n_samples),
            'V3': np.random.normal(0, 1, size=n_samples),
            'V4': np.random.normal(0, 1, size=n_samples),
            'V5': np.random.normal(0, 1, size=n_samples),
        }
        df = pd.DataFrame(data)
        # More realistic fraud signals
        fraud_prob = (
            (df['Amount'] > 300).astype(int) * 0.4 +
            (df['V1'] < -1.5).astype(int) * 0.4 +
            (df['V3'] > 1.5).astype(int) * 0.4
        )
        # Ensure at least some fraud cases
        df['Class'] = (fraud_prob + np.random.normal(0, 0.1, n_samples) > 0.4).astype(int)
        
        # Force at least 50 fraud cases if none generated
        if df['Class'].sum() < 50:
            indices = np.random.choice(df.index, 50, replace=False)
            df.loc[indices, 'Class'] = 1
            
        return df

    def train(self, df, max_samples=30000):
        """Trains the fraud detection model."""
        self.target_column = self.detect_target_column(df)
        df[self.target_column] = df[self.target_column].astype(int)
        
        # Sample for speed
        if len(df) > max_samples:
            fraud_df = df[df[self.target_column] == 1]
            normal_df = df[df[self.target_column] == 0].sample(n=min(max_samples - len(fraud_df), len(df[df[self.target_column] == 0])), random_state=42)
            df = pd.concat([fraud_df, normal_df]).sample(frac=1, random_state=42).reset_index(drop=True)
        
        X = df.drop(self.target_column, axis=1)
        y = df[self.target_column]
        self.feature_names = X.columns.tolist()

        # Impute and scale
        self.imputer = SimpleImputer(strategy='median')
        X_imputed = self.imputer.fit_transform(X)
        
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_imputed)

        # Handle class imbalance via class_weight
        n_classes = len(np.unique(y))
        if n_classes < 2:
            # Fallback if only one class is present (shouldn't happen with updated synthetic data)
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        else:
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
        
        self.model = RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            n_jobs=-1,
            class_weight='balanced'  # Handles class imbalance
        )
        self.model.fit(X_train, y_train)
        
        accuracy = self.model.score(X_test, y_test)
        fraud_count = y.sum()
        
        return {
            "status": "trained", 
            "accuracy": accuracy,
            "total_samples": len(df),
            "fraud_cases": int(fraud_count),
            "normal_cases": int(len(df) - fraud_count),
            "features": len(self.feature_names)
        }

    def predict(self, data_dict):
        """Predicts risk score and provides explanations."""
        df = pd.DataFrame([data_dict])
        
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = np.nan
        df = df[self.feature_names]

        # Process
        X_imputed = self.imputer.transform(df)
        X_scaled = self.scaler.transform(X_imputed)

        risk_score = self.model.predict_proba(X_scaled)[0][1]
        
        if risk_score < 0.3:
            category = "Normal"
        elif risk_score < 0.7:
            category = "Review"
        else:
            category = "High Risk"

        # Use feature importances for explanations
        importances = self.model.feature_importances_
        feature_contrib = sorted(zip(self.feature_names, importances), key=lambda x: x[1], reverse=True)
        
        explanations = []
        for feature_name, imp in feature_contrib[:5]:
            if imp > 0.01:
                feature_val = data_dict.get(feature_name, 0)
                if isinstance(feature_val, float):
                    feature_val = f"{feature_val:.2f}"
                
                if feature_name == 'Amount':
                    explanations.append(f"Transaction amount (${feature_val}) is a key factor.")
                elif feature_name == 'Time':
                    hours = float(data_dict.get('Time', 0)) / 3600
                    explanations.append(f"Transaction timing ({hours:.1f}h) is notable.")
                elif feature_name.startswith('V'):
                    explanations.append(f"Pattern {feature_name} ({feature_val}) contributes to assessment.")
                else:
                    explanations.append(f"{feature_name} ({feature_val}) influences risk.")

        # Create impact values for visualization (using scaled feature values * importance)
        impact_values = {}
        for i, (name, imp) in enumerate(feature_contrib[:10]):
            val = X_scaled[0][self.feature_names.index(name)]
            impact_values[name] = float(val * imp * np.sign(val))

        return {
            "risk_score": float(risk_score),
            "category": category,
            "explanations": explanations,
            "shap_values": impact_values,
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
