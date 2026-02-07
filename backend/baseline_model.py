"""
Logistic Regression Baseline Model for Fraud Detection
=======================================================

An interpretable baseline model implementation with:
- Class-weighted training for imbalance handling
- Comprehensive evaluation metrics
- Threshold optimization for business requirements
- Detailed analysis of strengths and limitations
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, precision_recall_curve,
    roc_curve, average_precision_score
)
import warnings
warnings.filterwarnings('ignore')


class LogisticRegressionBaseline:
    """
    Interpretable Logistic Regression baseline for fraud detection.
    
    WHY LOGISTIC REGRESSION AS BASELINE?
    =====================================
    1. Interpretability: Coefficients directly show feature importance
    2. Probability output: Natural risk score between 0-1
    3. Regulatory compliance: Can explain every decision
    4. Fast training: Works on large datasets
    5. Benchmark: Sets the bar for more complex models to beat
    """
    
    def __init__(self, class_weight='balanced', C=1.0, max_iter=1000):
        """
        Initialize the Logistic Regression baseline.
        
        Parameters:
        -----------
        class_weight : str or dict
            'balanced' automatically adjusts weights inversely proportional to class frequencies
            This is CRITICAL for fraud detection where fraud may be < 1% of data
            
        C : float
            Inverse regularization strength. Smaller = more regularization
            Helps prevent overfitting on rare fraud patterns
            
        max_iter : int
            Maximum iterations for solver convergence
        """
        self.class_weight = class_weight
        self.C = C
        self.max_iter = max_iter
        
        self.model = None
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_names = None
        self.threshold = 0.5  # Will be optimized
        self.evaluation_results = {}
        
    def preprocess(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """Preprocess features with imputation and scaling."""
        if fit:
            X_imputed = self.imputer.fit_transform(X)
            X_scaled = self.scaler.fit_transform(X_imputed)
        else:
            X_imputed = self.imputer.transform(X)
            X_scaled = self.scaler.transform(X_imputed)
        return X_scaled
    
    def train(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> dict:
        """
        Train the Logistic Regression model with comprehensive evaluation.
        
        CLASS WEIGHTING EXPLANATION:
        ============================
        With 'balanced' class_weight:
        - Weight for class i = n_samples / (n_classes * n_samples_i)
        - If fraud is 1% of data, it gets ~99x weight of normal transactions
        - This prevents the model from just predicting "not fraud" for everything
        
        Example with 100,000 transactions (1,000 fraud):
        - Normal weight: 100,000 / (2 * 99,000) ≈ 0.505
        - Fraud weight:  100,000 / (2 * 1,000) = 50.0
        - Fraud is weighted ~100x more in loss function
        """
        self.feature_names = X.columns.tolist()
        
        # Split data with stratification (maintain fraud ratio)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Preprocess
        X_train_processed = self.preprocess(X_train, fit=True)
        X_test_processed = self.preprocess(X_test, fit=False)
        
        # Calculate class weights for reporting
        n_samples = len(y_train)
        n_fraud = y_train.sum()
        n_normal = n_samples - n_fraud
        
        weight_normal = n_samples / (2 * n_normal)
        weight_fraud = n_samples / (2 * n_fraud)
        
        print("=" * 70)
        print("LOGISTIC REGRESSION BASELINE - TRAINING REPORT")
        print("=" * 70)
        print(f"\n📊 DATASET STATISTICS:")
        print(f"   Training samples: {len(y_train):,}")
        print(f"   Test samples: {len(y_test):,}")
        print(f"   Fraud rate (train): {n_fraud/n_samples*100:.2f}%")
        print(f"   Features: {len(self.feature_names)}")
        
        print(f"\n⚖️  CLASS WEIGHTS (balanced):")
        print(f"   Normal (0): {weight_normal:.4f}")
        print(f"   Fraud (1):  {weight_fraud:.4f}")
        print(f"   Fraud weight multiplier: {weight_fraud/weight_normal:.1f}x")
        
        # Train model
        self.model = LogisticRegression(
            class_weight=self.class_weight,
            C=self.C,
            max_iter=self.max_iter,
            solver='lbfgs',
            random_state=42
        )
        
        self.model.fit(X_train_processed, y_train)
        
        # Get predictions
        y_pred_proba = self.model.predict_proba(X_test_processed)[:, 1]
        y_pred = (y_pred_proba >= self.threshold).astype(int)
        
        # Evaluate
        results = self._comprehensive_evaluation(y_test, y_pred, y_pred_proba)
        
        # Optimize threshold
        optimal_threshold = self._optimize_threshold(y_test, y_pred_proba)
        
        # Re-evaluate with optimal threshold
        y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
        results_optimal = self._comprehensive_evaluation(
            y_test, y_pred_optimal, y_pred_proba, 
            prefix="OPTIMIZED"
        )
        
        self.threshold = optimal_threshold
        self.evaluation_results = {
            'default_threshold': results,
            'optimal_threshold': results_optimal,
            'optimal_threshold_value': optimal_threshold
        }
        
        # Feature importance analysis
        self._analyze_feature_importance()
        
        # Print strengths and limitations
        self._print_strengths_limitations()
        
        return self.evaluation_results
    
    def _comprehensive_evaluation(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_pred_proba: np.ndarray,
        prefix: str = "DEFAULT"
    ) -> dict:
        """
        Comprehensive model evaluation with business-focused metrics.
        
        METRIC INTERPRETATION FOR FRAUD DETECTION:
        ===========================================
        
        PRECISION: Of all transactions we flagged as fraud, how many actually were?
        - High precision = Few legitimate customers bothered
        - Low precision = Too many false alarms, customer friction
        - Business cost: Customer annoyance, investigation time wasted
        
        RECALL (Sensitivity): Of all actual frauds, how many did we catch?
        - High recall = Most fraud caught
        - Low recall = Letting fraudsters through
        - Business cost: Direct financial loss, reputation damage
        
        The TRADEOFF:
        - Increase threshold → Higher precision, lower recall (fewer alerts, miss more fraud)
        - Decrease threshold → Higher recall, lower precision (more alerts, catch more fraud)
        
        FALSE POSITIVES vs FALSE NEGATIVES:
        - False Positive: Blocking legitimate customer (friction cost ~$5-20)
        - False Negative: Missing actual fraud (financial loss ~$200-2000+)
        - Typically: FN cost >> FP cost, so optimize for recall first
        """
        
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)
        
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Derived metrics
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        print(f"\n{'='*70}")
        print(f"📈 EVALUATION METRICS ({prefix} THRESHOLD = {self.threshold:.3f})")
        print(f"{'='*70}")
        
        print(f"\n┌─────────────────────────────────────────────────────────────────────┐")
        print(f"│ CONFUSION MATRIX                                                    │")
        print(f"├─────────────────────────────────────────────────────────────────────┤")
        print(f"│                        Predicted                                    │")
        print(f"│                    Normal    │    Fraud                             │")
        print(f"│        ┌───────────────────────────────────┐                        │")
        print(f"│ Actual │ Normal  │   {tn:>6,}   │   {fp:>6,}  │ ← False Positives      │")
        print(f"│        │ Fraud   │   {fn:>6,}   │   {tp:>6,}  │ ← True Positives       │")
        print(f"│        └───────────────────────────────────┘                        │")
        print(f"│                       ↑                                             │")
        print(f"│               False Negatives                                       │")
        print(f"└─────────────────────────────────────────────────────────────────────┘")
        
        print(f"\n┌─────────────────────────────────────────────────────────────────────┐")
        print(f"│ PRIMARY METRICS                                                     │")
        print(f"├─────────────────────────────────────────────────────────────────────┤")
        print(f"│ PRECISION:     {precision:.4f}  │ Of flagged transactions, {precision*100:.1f}% are fraud │")
        print(f"│ RECALL:        {recall:.4f}  │ Caught {recall*100:.1f}% of all actual fraud        │")
        print(f"│ F1-SCORE:      {f1:.4f}  │ Harmonic mean of precision & recall  │")
        print(f"│ ROC-AUC:       {roc_auc:.4f}  │ Overall ranking quality              │")
        print(f"│ AVG PRECISION: {avg_precision:.4f}  │ Precision-Recall curve area          │")
        print(f"└─────────────────────────────────────────────────────────────────────┘")
        
        print(f"\n┌─────────────────────────────────────────────────────────────────────┐")
        print(f"│ ERROR ANALYSIS                                                      │")
        print(f"├─────────────────────────────────────────────────────────────────────┤")
        print(f"│ False Positive Rate: {fpr:.4f}  │ {fp:,} normal flagged as fraud      │")
        print(f"│ False Negative Rate: {fnr:.4f}  │ {fn:,} fraud MISSED                 │")
        print(f"│ Specificity:         {specificity:.4f}  │ {specificity*100:.1f}% of normal correctly cleared │")
        print(f"└─────────────────────────────────────────────────────────────────────┘")
        
        # Business impact estimation
        print(f"\n💰 BUSINESS IMPACT ESTIMATION (example costs):")
        print(f"   Assuming: FP cost = $15 (customer friction)")
        print(f"             FN cost = $500 (fraud loss)")
        fp_cost = fp * 15
        fn_cost = fn * 500
        total_cost = fp_cost + fn_cost
        print(f"   False Positive cost: ${fp_cost:,.0f}")
        print(f"   False Negative cost: ${fn_cost:,.0f}")
        print(f"   TOTAL ESTIMATED COST: ${total_cost:,.0f}")
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'average_precision': avg_precision,
            'confusion_matrix': cm,
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
            'true_positives': tp,
            'false_positive_rate': fpr,
            'false_negative_rate': fnr,
            'specificity': specificity
        }
    
    def _optimize_threshold(
        self, 
        y_true: np.ndarray, 
        y_pred_proba: np.ndarray
    ) -> float:
        """
        Optimize classification threshold based on business requirements.
        
        THRESHOLD OPTIMIZATION STRATEGY:
        =================================
        Goal: Minimize false positives WITHOUT missing high-risk cases
        
        Approach: Find threshold that achieves target recall (e.g., 85%)
                  while maximizing precision
        
        Business Logic:
        - We MUST catch at least X% of fraud (regulatory/business requirement)
        - Given that constraint, minimize customer friction (false positives)
        """
        print(f"\n{'='*70}")
        print("🎯 THRESHOLD OPTIMIZATION")
        print(f"{'='*70}")
        print("\nGoal: Maximize precision while maintaining recall >= 85%")
        print("(Catch at least 85% of fraud while minimizing false alarms)")
        
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)
        
        # Find threshold that achieves at least 85% recall
        target_recall = 0.85
        valid_indices = np.where(recalls >= target_recall)[0]
        
        if len(valid_indices) > 0:
            # Among thresholds meeting recall target, pick highest precision
            best_idx = valid_indices[np.argmax(precisions[valid_indices])]
            
            if best_idx < len(thresholds):
                optimal_threshold = thresholds[best_idx]
            else:
                optimal_threshold = thresholds[-1]
            
            print(f"\n✅ Optimal threshold found: {optimal_threshold:.4f}")
            print(f"   Expected Precision: {precisions[best_idx]:.4f}")
            print(f"   Expected Recall: {recalls[best_idx]:.4f}")
        else:
            # Fallback: maximize F1 score
            f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
            best_idx = np.argmax(f1_scores[:-1])  # Exclude last (always 0)
            optimal_threshold = thresholds[best_idx]
            print(f"\n⚠️  Could not achieve {target_recall*100}% recall.")
            print(f"   Using F1-optimized threshold: {optimal_threshold:.4f}")
        
        # Show threshold sensitivity analysis
        print(f"\n📊 THRESHOLD SENSITIVITY ANALYSIS:")
        print(f"   {'Threshold':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
        print(f"   {'-'*48}")
        
        for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            idx = np.argmin(np.abs(thresholds - t))
            if idx < len(precisions) and idx < len(recalls):
                f1_t = 2 * precisions[idx] * recalls[idx] / (precisions[idx] + recalls[idx] + 1e-10)
                print(f"   {t:<12.2f} {precisions[idx]:<12.4f} {recalls[idx]:<12.4f} {f1_t:<12.4f}")
        
        return optimal_threshold
    
    def _analyze_feature_importance(self):
        """
        Analyze and display feature importance from logistic regression coefficients.
        
        INTERPRETABILITY ADVANTAGE:
        ===========================
        Unlike black-box models, logistic regression coefficients directly tell us:
        - Direction: Positive coefficient → increases fraud probability
        - Magnitude: Larger |coefficient| → stronger effect
        - Odds ratio: exp(coef) = multiplicative change in odds per unit change
        """
        if self.model is None or self.feature_names is None:
            return
        
        coefficients = self.model.coef_[0]
        
        # Create feature importance DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': coefficients,
            'abs_coefficient': np.abs(coefficients),
            'odds_ratio': np.exp(coefficients)
        }).sort_values('abs_coefficient', ascending=False)
        
        print(f"\n{'='*70}")
        print("🔍 FEATURE IMPORTANCE ANALYSIS (Logistic Regression Coefficients)")
        print(f"{'='*70}")
        print("\nInterpretation:")
        print("- Positive coefficient → Feature INCREASES fraud probability")
        print("- Negative coefficient → Feature DECREASES fraud probability")
        print("- Odds Ratio: exp(coef) = multiplier on fraud odds per unit increase")
        
        print(f"\n{'Feature':<25} {'Coefficient':>12} {'Odds Ratio':>12} {'Effect':<20}")
        print("-" * 70)
        
        for _, row in importance_df.head(15).iterrows():
            effect = "↑ Increases risk" if row['coefficient'] > 0 else "↓ Decreases risk"
            print(f"{row['feature']:<25} {row['coefficient']:>12.4f} {row['odds_ratio']:>12.4f} {effect:<20}")
        
        # Most protective features (most negative)
        print(f"\n🛡️  MOST PROTECTIVE FEATURES (reduce fraud probability):")
        for _, row in importance_df.tail(5).iterrows():
            print(f"   {row['feature']}: coef={row['coefficient']:.4f}")
        
        # Most risky features (most positive)
        print(f"\n⚠️  HIGHEST RISK FEATURES (increase fraud probability):")
        for _, row in importance_df.head(5).iterrows():
            if row['coefficient'] > 0:
                print(f"   {row['feature']}: coef={row['coefficient']:.4f}")
        
        self.feature_importance = importance_df
    
    def _print_strengths_limitations(self):
        """Print detailed analysis of model strengths and limitations."""
        
        print(f"\n{'='*70}")
        print("📋 LOGISTIC REGRESSION: STRENGTHS & LIMITATIONS FOR FRAUD DETECTION")
        print(f"{'='*70}")
        
        print("""
┌─────────────────────────────────────────────────────────────────────┐
│ ✅ STRENGTHS                                                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ 1. FULL INTERPRETABILITY                                            │
│    • Every prediction can be explained via coefficients             │
│    • Regulators (PCI-DSS, GDPR) require explainable decisions       │
│    • Analysts can understand WHY a transaction was flagged          │
│    • Example: "Flagged because Amount increased fraud odds by 3.2x" │
│                                                                     │
│ 2. PROBABILITY CALIBRATION                                          │
│    • Outputs genuine probabilities (not just scores)                │
│    • 80% prediction ≈ 80% chance of fraud                           │
│    • Enables risk-based tiering (approve/review/reject)             │
│    • Can set business-meaningful thresholds                         │
│                                                                     │
│ 3. COMPUTATIONAL EFFICIENCY                                         │
│    • Trains in seconds on millions of records                       │
│    • Predicts in microseconds (real-time fraud detection)           │
│    • Low infrastructure cost                                        │
│    • Easy to retrain as fraud patterns change                       │
│                                                                     │
│ 4. ROBUST BASELINE                                                  │
│    • Sets performance floor for complex models to beat              │
│    • If neural network only slightly beats LR, LR is better choice  │
│    • Prevents over-engineering when simple solution works           │
│                                                                     │
│ 5. REGULARIZATION SUPPORT                                           │
│    • L1/L2 regularization prevents overfitting                      │
│    • Works well even with correlated features (common in fraud)     │
│    • Built-in feature selection with L1 penalty                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ ⚠️  LIMITATIONS                                                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ 1. LINEAR DECISION BOUNDARY                                         │
│    • Assumes fraud can be separated with a straight line            │
│    • Cannot capture complex non-linear fraud patterns               │
│    • Example: "Fraud if (Amount > $500 AND Time is night)"          │
│      → Requires manual interaction features                         │
│    • Mitigation: Create derived features (Amount × Time_night)      │
│                                                                     │
│ 2. FEATURE ENGINEERING DEPENDENT                                    │
│    • Quality heavily depends on engineered features                 │
│    • Manual effort to create good interactions                      │
│    • May miss patterns that deep learning would auto-discover       │
│    • Mitigation: Comprehensive feature engineering pipeline         │
│                                                                     │
│ 3. SENSITIVITY TO OUTLIERS                                          │
│    • Extreme values can distort coefficients                        │
│    • Requires robust scaling (RobustScaler)                         │
│    • May underperform on extreme fraud cases                        │
│    • Mitigation: Winsorization or robust preprocessing              │
│                                                                     │
│ 4. ASSUMES FEATURE INDEPENDENCE                                     │
│    • Multicollinearity affects coefficient interpretation           │
│    • Correlated features get split coefficient weights              │
│    • Mitigation: PCA or feature selection                           │
│                                                                     │
│ 5. LIMITED CAPACITY FOR EVOLVING PATTERNS                           │
│    • Fraudsters adapt; model coefficients become stale              │
│    • Requires regular retraining (weekly/monthly)                   │
│    • May lag behind novel fraud techniques                          │
│    • Mitigation: Ensemble with anomaly detection                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ 🎯 RECOMMENDATION                                                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ USE LOGISTIC REGRESSION WHEN:                                       │
│ • Interpretability is required (regulatory compliance)              │
│ • Fast real-time predictions are essential                          │
│ • Dataset is small-medium (<1M records)                             │
│ • Good feature engineering is available                             │
│ • Baseline comparison is needed                                     │
│                                                                     │
│ CONSIDER ALTERNATIVES WHEN:                                         │
│ • Complex non-linear patterns exist (use Random Forest/XGBoost)     │
│ • Very large datasets with deep patterns (use Neural Networks)      │
│ • Novel fraud detection needed (use Anomaly Detection + LR)         │
│                                                                     │
│ BEST PRACTICE: Use LR as interpretable baseline, then ensemble      │
│ with more complex models for production system.                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
""")
    
    def predict(self, X: pd.DataFrame) -> dict:
        """Make predictions with the trained model."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        X_processed = self.preprocess(X, fit=False)
        probabilities = self.model.predict_proba(X_processed)[:, 1]
        predictions = (probabilities >= self.threshold).astype(int)
        
        return {
            'predictions': predictions,
            'probabilities': probabilities,
            'threshold': self.threshold
        }
    
    def explain_prediction(self, X: pd.DataFrame, idx: int = 0) -> str:
        """
        Generate human-readable explanation for a single prediction.
        
        This is the KEY ADVANTAGE of logistic regression for fraud detection.
        """
        if self.model is None:
            raise ValueError("Model not trained.")
        
        X_processed = self.preprocess(X, fit=False)
        probability = self.model.predict_proba(X_processed)[idx, 1]
        
        # Get feature contributions
        coefficients = self.model.coef_[0]
        intercept = self.model.intercept_[0]
        
        contributions = X_processed[idx] * coefficients
        
        # Sort by absolute contribution
        contrib_df = pd.DataFrame({
            'feature': self.feature_names,
            'value': X.iloc[idx].values,
            'coefficient': coefficients,
            'contribution': contributions
        }).sort_values('contribution', key=abs, ascending=False)
        
        explanation = f"""
═══════════════════════════════════════════════════════════════════════
FRAUD PREDICTION EXPLANATION
═══════════════════════════════════════════════════════════════════════

🎯 PREDICTION: {'FRAUD' if probability >= self.threshold else 'NORMAL'}
   Risk Score: {probability:.2%}
   Threshold: {self.threshold:.2%}

📊 TOP CONTRIBUTING FACTORS:
"""
        for _, row in contrib_df.head(5).iterrows():
            direction = "↑ INCREASES" if row['contribution'] > 0 else "↓ DECREASES"
            explanation += f"""
   • {row['feature']}
     Value: {row['value']:.4f}
     {direction} fraud probability by {abs(row['contribution']):.4f}
"""
        
        explanation += """
═══════════════════════════════════════════════════════════════════════
"""
        return explanation


# =============================================================================
# DEMONSTRATION WITH SYNTHETIC DATA
# =============================================================================

def run_demonstration():
    """Run a complete demonstration of the baseline model."""
    
    print("\n" + "="*70)
    print("LOGISTIC REGRESSION FRAUD DETECTION - DEMONSTRATION")
    print("="*70)
    
    # Create synthetic fraud dataset
    np.random.seed(42)
    n_samples = 10000
    fraud_rate = 0.02  # 2% fraud
    
    n_fraud = int(n_samples * fraud_rate)
    n_normal = n_samples - n_fraud
    
    # Generate normal transactions
    normal_data = pd.DataFrame({
        'Time': np.random.randint(0, 172800, n_normal),
        'Amount': np.random.exponential(50, n_normal),
        'V1': np.random.normal(0, 1, n_normal),
        'V2': np.random.normal(0, 1, n_normal),
        'V3': np.random.normal(0, 1, n_normal),
        'V4': np.random.normal(0, 1, n_normal),
        'V5': np.random.normal(0, 1, n_normal),
        'Class': 0
    })
    
    # Generate fraud transactions (different patterns)
    fraud_data = pd.DataFrame({
        'Time': np.random.randint(0, 172800, n_fraud),
        'Amount': np.random.exponential(200, n_fraud) + 100,  # Higher amounts
        'V1': np.random.normal(-2, 1, n_fraud),  # Shifted distribution
        'V2': np.random.normal(1, 1.5, n_fraud),
        'V3': np.random.normal(2, 1, n_fraud),
        'V4': np.random.normal(0, 2, n_fraud),  # Higher variance
        'V5': np.random.normal(-1, 1, n_fraud),
        'Class': 1
    })
    
    # Combine
    df = pd.concat([normal_data, fraud_data], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
    
    # Add some derived features
    df['Amount_log'] = np.log1p(df['Amount'])
    df['is_high_amount'] = (df['Amount'] > df['Amount'].quantile(0.95)).astype(int)
    df['V1_V2_interaction'] = df['V1'] * df['V2']
    
    # Prepare data
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Train model
    model = LogisticRegressionBaseline(class_weight='balanced')
    results = model.train(X, y)
    
    # Show single prediction explanation
    print("\n" + "="*70)
    print("EXAMPLE: EXPLAINING A SINGLE PREDICTION")
    print("="*70)
    
    # Get a fraud case
    fraud_indices = df[df['Class'] == 1].index[:1]
    if len(fraud_indices) > 0:
        sample = X.iloc[fraud_indices]
        explanation = model.explain_prediction(sample, idx=0)
        print(explanation)
    
    return model, results


if __name__ == "__main__":
    model, results = run_demonstration()
