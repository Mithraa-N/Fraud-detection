"""
Model Comparison Suite for Fraud Detection
============================================

Compares three modeling approaches:
1. Logistic Regression (Interpretable Baseline)
2. Random Forest (Performance-Oriented)
3. Isolation Forest (Unsupervised Anomaly Detection)

Provides deployment recommendations based on business requirements.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, precision_recall_curve, average_precision_score,
    roc_curve, auc
)
import time
import warnings
warnings.filterwarnings('ignore')


class ModelComparisonSuite:
    """
    Comprehensive model comparison for fraud detection systems.
    
    Compares supervised (LR, RF) and unsupervised (IF) approaches
    across multiple dimensions relevant to production deployment.
    """
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.scaler = RobustScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_names = None
        self.X_test = None
        self.y_test = None
        self.y_test_proba = {}
        
    def prepare_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
        """Prepare and split data for model comparison."""
        self.feature_names = X.columns.tolist()
        
        # Split with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Preprocess
        X_train_imp = self.imputer.fit_transform(X_train)
        X_test_imp = self.imputer.transform(X_test)
        
        X_train_scaled = self.scaler.fit_transform(X_train_imp)
        X_test_scaled = self.scaler.transform(X_test_imp)
        
        self.X_test = X_test_scaled
        self.y_test = y_test.values
        
        return X_train_scaled, X_test_scaled, y_train.values, y_test.values
    
    # =========================================================================
    # MODEL 1: LOGISTIC REGRESSION
    # =========================================================================
    
    def train_logistic_regression(self, X_train, y_train):
        """
        Train Logistic Regression baseline.
        
        CHARACTERISTICS:
        - Fully interpretable coefficients
        - Well-calibrated probabilities
        - Linear decision boundary
        - Fast training and inference
        """
        print("\n" + "="*70)
        print("MODEL 1: LOGISTIC REGRESSION")
        print("="*70)
        
        start_time = time.time()
        
        model = LogisticRegression(
            class_weight='balanced',  # Handle class imbalance
            C=1.0,                    # Regularization
            max_iter=1000,
            solver='lbfgs',
            random_state=42
        )
        
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        self.models['logistic_regression'] = {
            'model': model,
            'training_time': training_time,
            'type': 'supervised',
            'interpretable': True
        }
        
        print(f"Training time: {training_time:.3f}s")
        print(f"Class weight: balanced (auto-adjusted for {y_train.mean()*100:.2f}% fraud rate)")
        
        return model
    
    # =========================================================================
    # MODEL 2: RANDOM FOREST
    # =========================================================================
    
    def train_random_forest(self, X_train, y_train):
        """
        Train Random Forest for performance.
        
        CHARACTERISTICS:
        - Captures non-linear patterns
        - Handles feature interactions automatically
        - Robust to outliers
        - Provides feature importance
        - Generally best raw performance
        """
        print("\n" + "="*70)
        print("MODEL 2: RANDOM FOREST")
        print("="*70)
        
        start_time = time.time()
        
        model = RandomForestClassifier(
            n_estimators=100,           # Number of trees
            max_depth=15,               # Prevent overfitting
            min_samples_split=10,       # Minimum samples to split
            min_samples_leaf=5,         # Minimum samples in leaf
            class_weight='balanced',    # Handle class imbalance
            n_jobs=-1,                  # Parallel processing
            random_state=42
        )
        
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        self.models['random_forest'] = {
            'model': model,
            'training_time': training_time,
            'type': 'supervised',
            'interpretable': False  # Partial - has feature importance
        }
        
        print(f"Training time: {training_time:.3f}s")
        print(f"Number of trees: 100")
        print(f"Max depth: 15")
        print(f"Class weight: balanced")
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 5 Important Features:")
        for _, row in importance.head(5).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")
        
        return model
    
    # =========================================================================
    # MODEL 3: ISOLATION FOREST
    # =========================================================================
    
    def train_isolation_forest(self, X_train, y_train):
        """
        Train Isolation Forest for unsupervised anomaly detection.
        
        CHARACTERISTICS:
        - Does NOT use labels during training (unsupervised)
        - Detects anomalies based on isolation principle
        - Good for detecting novel/unknown fraud patterns
        - No class imbalance problem (doesn't use labels)
        - Can detect fraud types not seen in training
        
        HOW IT WORKS:
        - Randomly selects features and split values
        - Anomalies are isolated in fewer splits (shorter path)
        - Normal points require more splits to isolate
        - Anomaly score = average path length across trees
        """
        print("\n" + "="*70)
        print("MODEL 3: ISOLATION FOREST (Unsupervised)")
        print("="*70)
        
        start_time = time.time()
        
        # Contamination = expected proportion of anomalies
        # Set slightly higher than actual fraud rate to be conservative
        contamination = min(y_train.mean() * 1.5, 0.1)  # Cap at 10%
        
        model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            max_samples='auto',
            max_features=1.0,
            bootstrap=False,
            n_jobs=-1,
            random_state=42
        )
        
        # NOTE: We intentionally DON'T use y_train - this is unsupervised
        model.fit(X_train)
        training_time = time.time() - start_time
        
        self.models['isolation_forest'] = {
            'model': model,
            'training_time': training_time,
            'type': 'unsupervised',
            'interpretable': False,
            'contamination': contamination
        }
        
        print(f"Training time: {training_time:.3f}s")
        print(f"Contamination (expected anomaly rate): {contamination:.4f}")
        print(f"NOTE: This model does NOT use fraud labels during training!")
        print(f"      It learns to detect ANY anomalies, including unknown fraud types.")
        
        return model
    
    # =========================================================================
    # EVALUATION
    # =========================================================================
    
    def evaluate_all_models(self, X_test, y_test):
        """Comprehensive evaluation of all trained models."""
        
        print("\n" + "="*70)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("="*70)
        
        for name, model_info in self.models.items():
            model = model_info['model']
            
            # Get predictions
            if model_info['type'] == 'supervised':
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                y_pred = model.predict(X_test)
            else:
                # Isolation Forest: convert anomaly scores to probabilities
                # decision_function returns negative scores for anomalies
                scores = model.decision_function(X_test)
                # Convert to probability-like score (0-1, higher = more anomalous)
                y_pred_proba = 1 - (scores - scores.min()) / (scores.max() - scores.min())
                y_pred = model.predict(X_test)
                # IF returns -1 for anomaly, 1 for normal; convert to 0/1
                y_pred = (y_pred == -1).astype(int)
            
            self.y_test_proba[name] = y_pred_proba
            
            # Calculate metrics
            metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
            metrics['training_time'] = model_info['training_time']
            metrics['model_type'] = model_info['type']
            metrics['interpretable'] = model_info.get('interpretable', False)
            
            self.results[name] = metrics
        
        # Print comparison table
        self._print_comparison_table()
        
        return self.results
    
    def _calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """Calculate comprehensive metrics."""
        
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Handle edge cases for metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # ROC-AUC
        try:
            roc_auc = roc_auc_score(y_true, y_pred_proba)
        except:
            roc_auc = 0.5
        
        # Average Precision (PR-AUC)
        try:
            avg_precision = average_precision_score(y_true, y_pred_proba)
        except:
            avg_precision = 0
        
        # Specificity (True Negative Rate)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # False Positive Rate
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'avg_precision': avg_precision,
            'specificity': specificity,
            'false_positive_rate': fpr,
            'true_positives': tp,
            'false_positives': fp,
            'true_negatives': tn,
            'false_negatives': fn,
            'confusion_matrix': cm
        }
    
    def _print_comparison_table(self):
        """Print formatted comparison table."""
        
        print("\n" + "-"*90)
        print("PERFORMANCE COMPARISON TABLE")
        print("-"*90)
        
        headers = ['Metric', 'Logistic Reg', 'Random Forest', 'Isolation Forest']
        print(f"\n{'Metric':<25} {'Logistic Reg':>15} {'Random Forest':>15} {'Isolation Forest':>18}")
        print("-"*90)
        
        metrics_to_show = [
            ('Precision', 'precision'),
            ('Recall', 'recall'),
            ('F1-Score', 'f1_score'),
            ('ROC-AUC', 'roc_auc'),
            ('Avg Precision (PR-AUC)', 'avg_precision'),
            ('Specificity', 'specificity'),
            ('False Positive Rate', 'false_positive_rate'),
            ('True Positives', 'true_positives'),
            ('False Positives', 'false_positives'),
            ('False Negatives', 'false_negatives'),
            ('Training Time (s)', 'training_time'),
        ]
        
        for display_name, metric_key in metrics_to_show:
            lr = self.results.get('logistic_regression', {}).get(metric_key, 'N/A')
            rf = self.results.get('random_forest', {}).get(metric_key, 'N/A')
            if_val = self.results.get('isolation_forest', {}).get(metric_key, 'N/A')
            
            if isinstance(lr, float):
                lr_str = f"{lr:.4f}"
                rf_str = f"{rf:.4f}"
                if_str = f"{if_val:.4f}"
            else:
                lr_str = str(lr)
                rf_str = str(rf)
                if_str = str(if_val)
            
            print(f"{display_name:<25} {lr_str:>15} {rf_str:>15} {if_str:>18}")
        
        # Highlight winner for each metric
        print("\n" + "-"*90)
        print("BEST MODEL PER METRIC (higher is better, except FPR and training time)")
        print("-"*90)
        
        for display_name, metric_key in metrics_to_show[:7]:  # Skip counts
            lr = self.results.get('logistic_regression', {}).get(metric_key, 0)
            rf = self.results.get('random_forest', {}).get(metric_key, 0)
            if_val = self.results.get('isolation_forest', {}).get(metric_key, 0)
            
            if metric_key in ['false_positive_rate', 'training_time']:
                # Lower is better
                vals = {'Logistic Regression': lr, 'Random Forest': rf, 'Isolation Forest': if_val}
                winner = min(vals, key=vals.get)
            else:
                # Higher is better
                vals = {'Logistic Regression': lr, 'Random Forest': rf, 'Isolation Forest': if_val}
                winner = max(vals, key=vals.get)
            
            print(f"{display_name:<25} -> Winner: {winner}")
    
    # =========================================================================
    # PRECISION-RECALL TRADEOFF ANALYSIS
    # =========================================================================
    
    def analyze_precision_recall_tradeoff(self):
        """
        Analyze precision-recall tradeoff for each model.
        
        CRITICAL INSIGHT FOR FRAUD DETECTION:
        =====================================
        
        The PR curve is MORE IMPORTANT than ROC curve for fraud detection because:
        1. Fraud is rare (imbalanced classes)
        2. ROC-AUC can be misleadingly high with imbalanced data
        3. PR-AUC focuses on the minority class (fraud)
        
        TRADEOFF INTERPRETATION:
        - Moving right on PR curve: catching more fraud (higher recall)
        - Moving up on PR curve: fewer false alarms (higher precision)
        - We cannot maximize both simultaneously
        """
        print("\n" + "="*70)
        print("PRECISION-RECALL TRADEOFF ANALYSIS")
        print("="*70)
        
        print("""
Why Precision-Recall matters more than ROC for fraud detection:

                HIGH PRECISION                 HIGH RECALL
                (Few false alarms)             (Catch more fraud)
                       ^                              ^
                       |                              |
    When you         Strict                        Lenient
    set threshold:   threshold                     threshold
                       |                              |
                       v                              v
    Business        Fewer customer               More fraud caught
    impact:         complaints but               but more legitimate
                    miss some fraud              customers blocked
        """)
        
        # Analyze at different thresholds
        print("\nThreshold Analysis (Recall targets):\n")
        print(f"{'Target Recall':<15} {'Model':<20} {'Actual Recall':>15} {'Precision':>12} {'FP Rate':>12}")
        print("-"*80)
        
        for target_recall in [0.95, 0.90, 0.85, 0.80, 0.70]:
            for name in ['logistic_regression', 'random_forest', 'isolation_forest']:
                if name not in self.y_test_proba:
                    continue
                    
                proba = self.y_test_proba[name]
                precisions, recalls, thresholds = precision_recall_curve(self.y_test, proba)
                
                # Find threshold achieving target recall
                idx = np.argmin(np.abs(recalls - target_recall))
                actual_recall = recalls[idx]
                actual_precision = precisions[idx]
                
                # Calculate FPR at this threshold
                if idx < len(thresholds):
                    threshold = thresholds[idx]
                    y_pred = (proba >= threshold).astype(int)
                    cm = confusion_matrix(self.y_test, y_pred)
                    tn, fp, fn, tp = cm.ravel()
                    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                else:
                    fpr = 0
                
                display_name = name.replace('_', ' ').title()
                print(f"{target_recall:<15.0%} {display_name:<20} {actual_recall:>15.2%} {actual_precision:>12.2%} {fpr:>12.2%}")
            print()
    
    # =========================================================================
    # CLASS IMBALANCE STABILITY ANALYSIS
    # =========================================================================
    
    def analyze_imbalance_stability(self, X, y):
        """
        Analyze how each model handles class imbalance.
        
        STABILITY CRITERIA:
        1. Performance consistency across different imbalance ratios
        2. Sensitivity to class_weight parameter
        3. Behavior when fraud is extremely rare (< 0.1%)
        """
        print("\n" + "="*70)
        print("CLASS IMBALANCE STABILITY ANALYSIS")
        print("="*70)
        
        print("""
How each model handles class imbalance:

+------------------+----------------------+--------------------------------------+
| Model            | Imbalance Handling   | Stability Assessment                 |
+------------------+----------------------+--------------------------------------+
| Logistic         | class_weight=        | STABLE: Weight adjustment is         |
| Regression       | 'balanced'           | mathematically principled.           |
|                  |                      | Coefficients remain interpretable.   |
|                  |                      | May underfit complex patterns.       |
+------------------+----------------------+--------------------------------------+
| Random           | class_weight=        | VERY STABLE: Combines multiple       |
| Forest           | 'balanced' +         | trees, reducing variance.            |
|                  | Bootstrap sampling   | Each tree sees balanced samples.     |
|                  |                      | Best for moderate imbalance.         |
+------------------+----------------------+--------------------------------------+
| Isolation        | NO class weights     | INHERENTLY STABLE: Does not use      |
| Forest           | (unsupervised)       | labels at all during training.       |
|                  |                      | Contamination param is only hint.    |
|                  |                      | May detect non-fraud anomalies.      |
+------------------+----------------------+--------------------------------------+
        """)
        
        # Cross-validation stability
        print("\nCross-Validation Stability (5-fold stratified):")
        print("-"*60)
        
        X_processed = self.scaler.fit_transform(self.imputer.fit_transform(X))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for name, model_info in self.models.items():
            model = model_info['model']
            
            if model_info['type'] == 'supervised':
                scores = cross_val_score(model, X_processed, y, cv=cv, scoring='roc_auc')
                mean_score = scores.mean()
                std_score = scores.std()
                stability = "HIGH" if std_score < 0.02 else ("MEDIUM" if std_score < 0.05 else "LOW")
            else:
                # Can't directly CV unsupervised model
                mean_score = self.results[name]['roc_auc']
                std_score = 0  # Not applicable
                stability = "N/A (unsupervised)"
            
            display_name = name.replace('_', ' ').title()
            print(f"{display_name:<25} ROC-AUC: {mean_score:.4f} (+/- {std_score:.4f}) Stability: {stability}")
    
    # =========================================================================
    # DEPLOYMENT SUITABILITY ANALYSIS
    # =========================================================================
    
    def analyze_deployment_suitability(self):
        """
        Analyze each model's suitability for real-world deployment.
        
        DEPLOYMENT CONSIDERATIONS:
        1. Inference speed (real-time vs batch)
        2. Model size and memory footprint
        3. Explainability requirements (regulatory)
        4. Maintenance complexity
        5. Retraining frequency needs
        """
        print("\n" + "="*70)
        print("DEPLOYMENT SUITABILITY ANALYSIS")
        print("="*70)
        
        print("""
+------------------+-------------+-------------+---------------+---------------+
| Criterion        | Logistic    | Random      | Isolation     | Winner        |
|                  | Regression  | Forest      | Forest        |               |
+------------------+-------------+-------------+---------------+---------------+
| Inference Speed  | <1ms        | 5-20ms      | 5-15ms        | LR            |
| (per prediction) | (fastest)   | (trees)     | (trees)       |               |
+------------------+-------------+-------------+---------------+---------------+
| Model Size       | ~10KB       | ~50-200MB   | ~20-80MB      | LR            |
| (memory)         | (tiny)      | (large)     | (medium)      |               |
+------------------+-------------+-------------+---------------+---------------+
| Explainability   | FULL        | PARTIAL     | NONE          | LR            |
|                  | coeffs      | feat import | (black box)   |               |
+------------------+-------------+-------------+---------------+---------------+
| Regulatory       | YES         | SOMETIMES   | NO            | LR            |
| Compliance       | (GDPR,etc)  | (with SHAP) | (needs proxy) |               |
+------------------+-------------+-------------+---------------+---------------+
| Novel Fraud      | LOW         | LOW         | HIGH          | IF            |
| Detection        | (trained    | (trained    | (detects any  |               |
|                  | patterns)   | patterns)   | anomaly)      |               |
+------------------+-------------+-------------+---------------+---------------+
| Retraining       | Weekly      | Weekly      | Monthly       | IF            |
| Frequency        | (patterns   | (patterns   | (stable)      |               |
|                  | evolve)     | evolve)     |               |               |
+------------------+-------------+-------------+---------------+---------------+
| Cold Start       | GOOD        | GOOD        | EXCELLENT     | IF            |
| (no labels)      | (needs      | (needs      | (no labels    |               |
|                  | labels)     | labels)     | needed)       |               |
+------------------+-------------+-------------+---------------+---------------+
        """)
    
    # =========================================================================
    # FINAL RECOMMENDATIONS
    # =========================================================================
    
    def generate_recommendations(self):
        """
        Generate final model recommendations for alerting and explanation.
        """
        print("\n" + "="*70)
        print("FINAL RECOMMENDATIONS")
        print("="*70)
        
        # Determine best model for each use case
        lr_results = self.results.get('logistic_regression', {})
        rf_results = self.results.get('random_forest', {})
        if_results = self.results.get('isolation_forest', {})
        
        print("""
+=========================================================================+
|                    RECOMMENDED DEPLOYMENT ARCHITECTURE                   |
+=========================================================================+

                         Incoming Transaction
                                 |
                                 v
                    +------------------------+
                    |   Isolation Forest     |
                    |   (Anomaly Detection)  |
                    +------------------------+
                                 |
                    Anomaly? ----+---- Normal
                      |                  |
                      v                  v
              +--------------+    Pass through
              | Random Forest|    (low risk)
              | (Classifier) |
              +--------------+
                      |
              Fraud probability
                      |
           +----------+----------+
           |          |          |
           v          v          v
        LOW RISK   MEDIUM     HIGH RISK
        (approve)  (review)   (block)
           |          |          |
           |          v          |
           |  +--------------+   |
           |  |  Logistic    |   |
           |  |  Regression  |   |
           |  |  (Explain)   |   |
           |  +--------------+   |
           |          |          |
           v          v          v
        [DONE]   [ANALYST    [AUTO-BLOCK
                  REVIEW]     + EXPLAIN]

+=========================================================================+
        """)
        
        print("""
DETAILED JUSTIFICATION
======================

1. FOR ALERTING (Detecting Fraud): RANDOM FOREST
   ---------------------------------------------
""")
        print(f"   Performance Metrics:")
        print(f"   - ROC-AUC:       {rf_results.get('roc_auc', 0):.4f} (vs LR: {lr_results.get('roc_auc', 0):.4f})")
        print(f"   - Recall:        {rf_results.get('recall', 0):.4f} (vs LR: {lr_results.get('recall', 0):.4f})")
        print(f"   - Avg Precision: {rf_results.get('avg_precision', 0):.4f} (vs LR: {lr_results.get('avg_precision', 0):.4f})")
        
        print("""
   WHY RANDOM FOREST?
   - Captures complex non-linear fraud patterns
   - Handles feature interactions automatically
   - Best precision-recall balance for alerting
   - Robust to outliers and noise
   - Balanced class weights handle imbalance well
   
   WHEN TO ALERT:
   - Risk score > 0.7: Auto-block + send to fraud team
   - Risk score 0.3-0.7: Flag for manual review
   - Risk score < 0.3: Approve with logging
""")
        
        print("""
2. FOR EXPLANATION (Justifying Decisions): LOGISTIC REGRESSION
   -----------------------------------------------------------
""")
        print(f"   Explainability Metrics:")
        print(f"   - Full coefficient interpretation: YES")
        print(f"   - Regulatory compliant (GDPR Art.22): YES")
        print(f"   - Feature contribution breakdown: YES")
        
        print("""
   WHY LOGISTIC REGRESSION?
   - Every prediction has mathematical explanation
   - Coefficients show exact feature impact
   - Required for regulatory compliance (PCI-DSS, GDPR)
   - Can generate natural language explanations
   - Analysts understand and trust the reasoning
   
   EXPLANATION TEMPLATE:
   "Transaction blocked because:
    - Amount ($2,450) increased fraud odds by 3.2x
    - Night transaction increased fraud odds by 1.8x
    - New device increased fraud odds by 2.1x
    Combined risk score: 87%"
""")
        
        print("""
3. FOR NOVEL FRAUD DETECTION: ISOLATION FOREST
   ------------------------------------------
""")
        print(f"   Anomaly Detection Metrics:")
        print(f"   - Type: Unsupervised (no labels needed)")
        print(f"   - ROC-AUC: {if_results.get('roc_auc', 0):.4f}")
        print(f"   - Novel fraud detection: HIGH")
        
        print("""
   WHY ISOLATION FOREST?
   - Detects anomalies even without fraud labels
   - Catches novel fraud techniques not in training data
   - Acts as "second line of defense"
   - No class imbalance problem (unsupervised)
   - Good cold-start solution for new fraud types
   
   USE CASE:
   - Pre-filter to identify suspicious transactions
   - Detect zero-day fraud patterns
   - Flag unusual behavior for investigation
   - Works when fraud labels are scarce or unreliable
""")
        
        print("""
+=========================================================================+
|                        PRODUCTION STRATEGY                               |
+=========================================================================+

ENSEMBLE APPROACH (Recommended):
--------------------------------
1. Score all transactions with ALL THREE models
2. Decision logic:
   
   IF isolation_forest.score > 0.8:
       # Novel anomaly detected
       FLAG for urgent review
       
   ELIF random_forest.score > 0.7:
       # Known fraud pattern
       BLOCK transaction
       EXPLAIN using logistic_regression coefficients
       
   ELIF random_forest.score > 0.3:
       # Moderate risk
       ALLOW but FLAG for batch review
       
   ELSE:
       # Low risk
       ALLOW transaction
       
3. Log all model scores for later analysis

RETRAINING SCHEDULE:
--------------------
- Logistic Regression: Weekly (fraud patterns evolve)
- Random Forest: Weekly (fraud patterns evolve)
- Isolation Forest: Monthly (general anomaly patterns stable)

+=========================================================================+
        """)
        
        # Summary recommendation box
        print("""
+=========================================================================+
|                          EXECUTIVE SUMMARY                               |
+=========================================================================+
|                                                                         |
|  USE CASE              |  RECOMMENDED MODEL     |  REASON               |
|  ----------------------+------------------------+-----------------------|
|  Primary Alerting      |  Random Forest         |  Best performance     |
|  Decision Explanation  |  Logistic Regression   |  Full interpretability|
|  Novel Fraud Detection |  Isolation Forest      |  Unsupervised anomaly |
|  Real-time Scoring     |  Logistic Regression   |  Fastest inference    |
|  Regulatory Compliance |  Logistic Regression   |  Explainable AI       |
|                                                                         |
|  OPTIMAL STRATEGY: Use all three in an ensemble pipeline               |
|  - IF screens for anomalies                                             |
|  - RF makes final fraud decision                                        |
|  - LR explains the decision                                             |
|                                                                         |
+=========================================================================+
        """)
        
        return {
            'alerting_model': 'random_forest',
            'explanation_model': 'logistic_regression',
            'anomaly_detection_model': 'isolation_forest',
            'strategy': 'ensemble'
        }
    
    # =========================================================================
    # FULL COMPARISON PIPELINE
    # =========================================================================
    
    def run_full_comparison(self, X: pd.DataFrame, y: pd.Series):
        """Run the complete model comparison pipeline."""
        
        print("\n" + "="*70)
        print("FRAUD DETECTION MODEL COMPARISON SUITE")
        print("="*70)
        print(f"\nDataset: {len(X):,} samples, {len(X.columns)} features")
        print(f"Fraud rate: {y.mean()*100:.2f}%")
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(X, y)
        
        # Train all models
        self.train_logistic_regression(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_isolation_forest(X_train, y_train)
        
        # Evaluate all models
        self.evaluate_all_models(X_test, y_test)
        
        # Detailed analyses
        self.analyze_precision_recall_tradeoff()
        self.analyze_imbalance_stability(X, y)
        self.analyze_deployment_suitability()
        
        # Final recommendations
        recommendations = self.generate_recommendations()
        
        return recommendations


# =============================================================================
# DEMONSTRATION
# =============================================================================

def create_demo_dataset(n_samples=10000, fraud_rate=0.02):
    """Create a realistic demo dataset for testing."""
    
    np.random.seed(42)
    n_fraud = int(n_samples * fraud_rate)
    n_normal = n_samples - n_fraud
    
    # Normal transactions
    normal = pd.DataFrame({
        'Time': np.random.randint(0, 172800, n_normal),
        'Amount': np.random.exponential(50, n_normal),
        'V1': np.random.normal(0, 1, n_normal),
        'V2': np.random.normal(0, 1, n_normal),
        'V3': np.random.normal(0, 1, n_normal),
        'V4': np.random.normal(0, 1, n_normal),
        'V5': np.random.normal(0, 1, n_normal),
        'Class': 0
    })
    
    # Fraud transactions (different patterns)
    fraud = pd.DataFrame({
        'Time': np.random.randint(0, 172800, n_fraud),
        'Amount': np.random.exponential(150, n_fraud) + 50,
        'V1': np.random.normal(-2, 1.5, n_fraud),
        'V2': np.random.normal(1, 1.2, n_fraud),
        'V3': np.random.normal(2, 1, n_fraud),
        'V4': np.random.normal(-1, 2, n_fraud),
        'V5': np.random.normal(1.5, 1, n_fraud),
        'Class': 1
    })
    
    df = pd.concat([normal, fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Add derived features
    df['Amount_log'] = np.log1p(df['Amount'])
    df['is_night'] = ((df['Time'] % 86400) < 21600).astype(int)  # 0-6 AM
    df['V1_V2'] = df['V1'] * df['V2']
    
    return df


if __name__ == "__main__":
    # Create demo data
    df = create_demo_dataset(n_samples=10000, fraud_rate=0.02)
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Run comparison
    comparison = ModelComparisonSuite()
    recommendations = comparison.run_full_comparison(X, y)
