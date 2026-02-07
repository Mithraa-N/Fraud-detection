"""
Comprehensive Error Analysis for Fraud Detection
=================================================

This module performs detailed analysis of:
1. False Positives - Legitimate transactions incorrectly flagged
2. False Negatives - Fraud that slipped through
3. Prediction Bias - Systematic errors affecting specific groups
4. Ethical & Operational Risks - Real-world implications

For each error type, we identify:
- Root causes
- Business impact
- Mitigation strategies
"""

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


@dataclass
class ErrorCase:
    """Represents a single prediction error."""
    index: int
    true_label: int
    predicted_label: int
    probability: float
    features: Dict
    error_type: str  # 'false_positive' or 'false_negative'
    likely_cause: str
    severity: str  # 'low', 'medium', 'high', 'critical'


class ErrorAnalyzer:
    """
    Comprehensive error analysis for fraud detection systems.
    
    ERROR TAXONOMY:
    ===============
    
    FALSE POSITIVES (Type I Error):
        Definition: Legitimate transaction blocked/flagged as fraud
        Impact: Customer friction, lost revenue, reputation damage
        Causes: Model overfit, unusual but legitimate behavior, data issues
        
    FALSE NEGATIVES (Type II Error):
        Definition: Actual fraud not detected
        Impact: Direct financial loss, regulatory penalties, victim harm
        Causes: Novel fraud patterns, adversarial evasion, model blind spots
        
    BIAS:
        Definition: Systematic errors affecting specific groups
        Impact: Discrimination, regulatory violations, ethical harm
        Causes: Training data imbalance, proxy variables, historical bias
    """
    
    def __init__(self):
        self.error_cases = []
        self.analysis_results = {}
        self.bias_assessment = {}
        
    def analyze_errors(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        X: pd.DataFrame,
        feature_names: List[str] = None
    ) -> Dict:
        """
        Perform comprehensive error analysis.
        
        Parameters:
        -----------
        y_true : array
            True labels (0 = normal, 1 = fraud)
        y_pred : array
            Predicted labels
        y_pred_proba : array
            Predicted probabilities
        X : DataFrame
            Original features for error case analysis
        feature_names : list
            Names of features
        """
        if feature_names is None:
            feature_names = X.columns.tolist() if hasattr(X, 'columns') else [f'feature_{i}' for i in range(X.shape[1])]
        
        # Get confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        print("\n" + "=" * 80)
        print("COMPREHENSIVE ERROR ANALYSIS REPORT")
        print("=" * 80)
        
        # 1. Overview
        self._print_error_overview(cm, y_true, y_pred)
        
        # 2. False Positive Analysis
        fp_analysis = self._analyze_false_positives(
            y_true, y_pred, y_pred_proba, X, feature_names
        )
        
        # 3. False Negative Analysis
        fn_analysis = self._analyze_false_negatives(
            y_true, y_pred, y_pred_proba, X, feature_names
        )
        
        # 4. Bias Analysis
        bias_analysis = self._analyze_prediction_bias(
            y_true, y_pred, y_pred_proba, X, feature_names
        )
        
        # 5. Ethical & Operational Risks
        risk_analysis = self._analyze_ethical_operational_risks(
            y_true, y_pred, fp_analysis, fn_analysis, bias_analysis
        )
        
        # 6. Mitigation Strategies
        self._generate_mitigation_strategies(
            fp_analysis, fn_analysis, bias_analysis, risk_analysis
        )
        
        self.analysis_results = {
            'false_positives': fp_analysis,
            'false_negatives': fn_analysis,
            'bias': bias_analysis,
            'risks': risk_analysis,
            'confusion_matrix': cm
        }
        
        return self.analysis_results
    
    def _print_error_overview(self, cm, y_true, y_pred):
        """Print overview of all errors."""
        tn, fp, fn, tp = cm.ravel()
        total = len(y_true)
        
        print(f"""
================================================================================
1. ERROR OVERVIEW
================================================================================

CONFUSION MATRIX:
                          Predicted
                      Normal    Fraud
              +----------+----------+
    Actual    |          |          |
    Normal    |  {tn:>6}  |  {fp:>6}  |  <- {fp} False Positives
              +----------+----------+
    Fraud     |  {fn:>6}  |  {tp:>6}  |  <- {fn} False Negatives  
              +----------+----------+

SUMMARY STATISTICS:
-------------------
Total transactions:     {total:>10,}
Correctly classified:   {tn + tp:>10,} ({(tn+tp)/total*100:.2f}%)
Misclassified:          {fp + fn:>10,} ({(fp+fn)/total*100:.2f}%)

FALSE POSITIVES:        {fp:>10,} ({fp/(tn+fp)*100:.2f}% of normal transactions blocked)
FALSE NEGATIVES:        {fn:>10,} ({fn/(fn+tp)*100:.2f}% of fraud missed)

ERROR RATIO:            {fp/max(fn,1):.2f} FP per FN
                        (For every fraud missed, {fp/max(fn,1):.1f} legitimate customers blocked)
        """)
    
    # =========================================================================
    # FALSE POSITIVE ANALYSIS
    # =========================================================================
    
    def _analyze_false_positives(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        X: pd.DataFrame,
        feature_names: List[str]
    ) -> Dict:
        """
        Detailed analysis of false positives.
        
        FALSE POSITIVE ROOT CAUSES:
        ===========================
        
        1. UNUSUAL BUT LEGITIMATE BEHAVIOR
           - First-time large purchase
           - Travel to new location
           - Gift purchases
           - Business expenses
           
        2. DATA QUALITY ISSUES
           - Missing data filled with defaults
           - Encoding errors
           - Outdated customer profiles
           
        3. MODEL LIMITATIONS
           - Overfitting to historical patterns
           - Overreliance on amount/time features
           - Insufficient customer context
           
        4. CONCEPT DRIFT
           - Changing legitimate behavior patterns
           - New product launches
           - Seasonal variations not captured
        """
        # Get false positive indices
        fp_mask = (y_true == 0) & (y_pred == 1)
        fp_indices = np.where(fp_mask)[0]
        
        print(f"""
================================================================================
2. FALSE POSITIVE ANALYSIS
================================================================================

DEFINITION:
-----------
False Positive = Legitimate transaction incorrectly flagged as fraud

BUSINESS IMPACT:
----------------
- Customer friction and frustration
- Lost sales (transaction blocked)
- Increased support costs
- Potential customer churn
- Brand reputation damage

FOUND {len(fp_indices)} FALSE POSITIVES
        """)
        
        if len(fp_indices) == 0:
            print("No false positives found in this dataset.")
            return {'count': 0, 'causes': {}, 'high_priority': []}
        
        # Analyze FP characteristics
        fp_data = X.iloc[fp_indices] if hasattr(X, 'iloc') else X[fp_indices]
        fp_proba = y_pred_proba[fp_indices]
        
        # Categorize FPs by likely cause
        causes = defaultdict(list)
        high_priority_fps = []
        
        for i, idx in enumerate(fp_indices):
            features = dict(zip(feature_names, X.iloc[idx] if hasattr(X, 'iloc') else X[idx]))
            prob = fp_proba[i]
            
            # Determine likely cause
            cause = self._identify_fp_cause(features, prob)
            causes[cause].append(idx)
            
            # High priority if probability was very high (confident but wrong)
            if prob > 0.8:
                high_priority_fps.append({
                    'index': idx,
                    'probability': prob,
                    'features': features,
                    'cause': cause
                })
        
        # Print cause breakdown
        print("\nFALSE POSITIVE CAUSES (Categorized):")
        print("-" * 50)
        
        cause_descriptions = {
            'high_amount': 'High transaction amount (unusual but legitimate)',
            'unusual_time': 'Unusual transaction time (night/weekend)',
            'new_pattern': 'First-time or rare pattern for customer',
            'data_quality': 'Missing or anomalous data fields',
            'model_uncertainty': 'Near-threshold predictions (model unsure)',
            'unknown': 'Unknown cause (requires investigation)'
        }
        
        for cause, indices in sorted(causes.items(), key=lambda x: -len(x[1])):
            pct = len(indices) / len(fp_indices) * 100
            desc = cause_descriptions.get(cause, cause)
            print(f"\n  {cause.upper()}: {len(indices)} cases ({pct:.1f}%)")
            print(f"  Description: {desc}")
        
        # High priority FPs
        if high_priority_fps:
            print(f"\n\nHIGH PRIORITY FALSE POSITIVES: {len(high_priority_fps)}")
            print("-" * 50)
            print("These cases had high confidence but were WRONG:")
            
            for i, fp in enumerate(high_priority_fps[:5]):
                print(f"\n  Case {i+1}: Index {fp['index']}")
                print(f"    Probability: {fp['probability']:.1%} (confident but wrong)")
                print(f"    Likely Cause: {fp['cause']}")
                # Print key suspicious features
                amount = fp['features'].get('Amount', fp['features'].get('amount', 'N/A'))
                print(f"    Amount: {amount}")
        
        return {
            'count': len(fp_indices),
            'indices': fp_indices.tolist(),
            'causes': dict(causes),
            'high_priority': high_priority_fps,
            'avg_probability': float(np.mean(fp_proba)),
            'max_probability': float(np.max(fp_proba))
        }
    
    def _identify_fp_cause(self, features: Dict, prob: float) -> str:
        """Identify the likely cause of a false positive."""
        
        # Check for high amount
        amount = features.get('Amount', features.get('amount', 0))
        if amount > 500:
            return 'high_amount'
        
        # Check for unusual time
        is_night = features.get('is_night', features.get('is_night_transaction', 0))
        if is_night:
            return 'unusual_time'
        
        # Check for data quality issues
        missing_count = features.get('total_missing_fields', 0)
        if missing_count > 0:
            return 'data_quality'
        
        # Near-threshold - model uncertainty
        if 0.4 <= prob <= 0.6:
            return 'model_uncertainty'
        
        # Check for outlier V features
        v_features = [v for k, v in features.items() if k.startswith('V') and isinstance(v, (int, float))]
        if v_features and max(abs(v) for v in v_features) > 3:
            return 'new_pattern'
        
        return 'unknown'
    
    # =========================================================================
    # FALSE NEGATIVE ANALYSIS
    # =========================================================================
    
    def _analyze_false_negatives(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        X: pd.DataFrame,
        feature_names: List[str]
    ) -> Dict:
        """
        Detailed analysis of false negatives.
        
        FALSE NEGATIVE ROOT CAUSES:
        ===========================
        
        1. NOVEL FRAUD PATTERNS
           - New attack vectors not in training data
           - Sophisticated adversarial fraud
           - Emerging fraud techniques
           
        2. "LOW AND SLOW" FRAUD
           - Small amounts to avoid detection
           - Mimics normal transaction patterns
           - Gradual account takeover
           
        3. INSIDER/SYNTHETIC FRAUD  
           - Uses real customer patterns
           - Synthetic identity fraud
           - First-party fraud (customer is fraudster)
           
        4. MODEL BLIND SPOTS
           - Underrepresented fraud types in training
           - Feature gaps
           - Temporal pattern blindness
        """
        # Get false negative indices
        fn_mask = (y_true == 1) & (y_pred == 0)
        fn_indices = np.where(fn_mask)[0]
        
        print(f"""
================================================================================
3. FALSE NEGATIVE ANALYSIS
================================================================================

DEFINITION:
-----------
False Negative = Actual fraud that was NOT detected

BUSINESS IMPACT:
----------------
- DIRECT FINANCIAL LOSS (most critical)
- Chargeback fees ($25-100 per transaction)
- Investigation and remediation costs
- Regulatory penalties
- Customer trust damage
- Victim harm

FOUND {len(fn_indices)} FALSE NEGATIVES
        """)
        
        if len(fn_indices) == 0:
            print("No false negatives found - all fraud was detected!")
            return {'count': 0, 'causes': {}, 'critical': []}
        
        # Analyze FN characteristics
        fn_proba = y_pred_proba[fn_indices]
        
        # Categorize FNs by likely cause and severity
        causes = defaultdict(list)
        critical_fns = []
        
        for i, idx in enumerate(fn_indices):
            features = dict(zip(feature_names, X.iloc[idx] if hasattr(X, 'iloc') else X[idx]))
            prob = fn_proba[i]
            
            cause = self._identify_fn_cause(features, prob)
            causes[cause].append(idx)
            
            # Calculate severity based on amount
            amount = features.get('Amount', features.get('amount', 0))
            severity = self._calculate_fn_severity(amount, prob)
            
            if severity in ['high', 'critical']:
                critical_fns.append({
                    'index': idx,
                    'probability': prob,
                    'amount': amount,
                    'features': features,
                    'cause': cause,
                    'severity': severity
                })
        
        # Print cause breakdown
        print("\nFALSE NEGATIVE CAUSES (Categorized):")
        print("-" * 50)
        
        cause_descriptions = {
            'low_amount': 'Low amount fraud (designed to evade detection)',
            'mimics_normal': 'Mimics normal transaction patterns',
            'novel_pattern': 'Novel fraud pattern not in training data',
            'near_threshold': 'Near decision threshold (narrowly missed)',
            'synthetic_identity': 'Potential synthetic/first-party fraud',
            'unknown': 'Unknown pattern (requires deep investigation)'
        }
        
        for cause, indices in sorted(causes.items(), key=lambda x: -len(x[1])):
            pct = len(indices) / len(fn_indices) * 100
            desc = cause_descriptions.get(cause, cause)
            print(f"\n  {cause.upper()}: {len(indices)} cases ({pct:.1f}%)")
            print(f"  Description: {desc}")
        
        # Critical FNs (high value fraud missed)
        critical_fns.sort(key=lambda x: x['amount'], reverse=True)
        
        if critical_fns:
            print(f"\n\nCRITICAL FALSE NEGATIVES: {len(critical_fns)}")
            print("-" * 50)
            print("These are HIGH-VALUE fraud cases that were MISSED:")
            
            total_loss = sum(fn['amount'] for fn in critical_fns)
            print(f"TOTAL POTENTIAL LOSS: ${total_loss:,.2f}")
            
            for i, fn in enumerate(critical_fns[:5]):
                print(f"\n  Case {i+1}: Index {fn['index']}")
                print(f"    Amount: ${fn['amount']:,.2f}")
                print(f"    Probability: {fn['probability']:.1%} (below threshold)")
                print(f"    Severity: {fn['severity'].upper()}")
                print(f"    Likely Cause: {fn['cause']}")
        
        # Risk assessment
        print(f"\n\nRISK ASSESSMENT:")
        print("-" * 50)
        
        total_fraud_amount = sum(
            X.iloc[idx].get('Amount', X.iloc[idx].get('amount', 0)) if hasattr(X, 'iloc') 
            else X[idx][feature_names.index('Amount')] if 'Amount' in feature_names else 0
            for idx in fn_indices
        )
        
        print(f"Total fraud amount missed: ${total_fraud_amount:,.2f}")
        print(f"Average probability of missed fraud: {np.mean(fn_proba):.1%}")
        print(f"Highest probability missed: {np.max(fn_proba):.1%}")
        
        return {
            'count': len(fn_indices),
            'indices': fn_indices.tolist(),
            'causes': dict(causes),
            'critical': critical_fns,
            'total_amount_missed': total_fraud_amount,
            'avg_probability': float(np.mean(fn_proba)),
            'max_probability': float(np.max(fn_proba))
        }
    
    def _identify_fn_cause(self, features: Dict, prob: float) -> str:
        """Identify the likely cause of a false negative."""
        
        amount = features.get('Amount', features.get('amount', 0))
        
        # Low amount fraud (designed to evade)
        if amount < 50:
            return 'low_amount'
        
        # Near threshold - almost caught
        if prob > 0.4:
            return 'near_threshold'
        
        # Very low probability - looks completely normal
        if prob < 0.2:
            # Check if features look normal
            v_features = [v for k, v in features.items() if k.startswith('V') and isinstance(v, (int, float))]
            if v_features and all(abs(v) < 2 for v in v_features):
                return 'mimics_normal'
            else:
                return 'novel_pattern'
        
        # Check for synthetic identity indicators
        missing = features.get('total_missing_fields', 0)
        if missing == 0 and prob < 0.3:
            return 'synthetic_identity'
        
        return 'unknown'
    
    def _calculate_fn_severity(self, amount: float, prob: float) -> str:
        """Calculate severity of a false negative."""
        if amount > 1000:
            return 'critical'
        elif amount > 500:
            return 'high'
        elif amount > 100:
            return 'medium'
        else:
            return 'low'
    
    # =========================================================================
    # BIAS ANALYSIS
    # =========================================================================
    
    def _analyze_prediction_bias(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        X: pd.DataFrame,
        feature_names: List[str]
    ) -> Dict:
        """
        Analyze potential bias in model predictions.
        
        BIAS TYPES IN FRAUD DETECTION:
        ===============================
        
        1. AMOUNT BIAS
           - Higher amounts may be flagged disproportionately
           - Low-value fraud may be systematically missed
           
        2. TEMPORAL BIAS
           - Certain times/days may have higher FP rates
           - Weekend/night transactions over-flagged
           
        3. GEOGRAPHIC BIAS
           - Certain regions may have higher FP rates
           - IP-based features may encode location bias
           
        4. CUSTOMER TENURE BIAS
           - New customers flagged more often
           - Long-term customers may get false trust
           
        5. HISTORICAL BIAS
           - Training data may encode past discrimination
           - Self-fulfilling prophecy of investigation
        """
        print(f"""
================================================================================
4. PREDICTION BIAS ANALYSIS
================================================================================

Bias occurs when model errors are NOT randomly distributed, but 
systematically affect certain groups or characteristics.

Why this matters:
- Regulatory compliance (ECOA, GDPR)
- Customer fairness
- Legal liability
- Reputational risk
        """)
        
        bias_results = {}
        
        # 1. Amount-based bias
        print("\n4.1 AMOUNT-BASED BIAS ANALYSIS")
        print("-" * 50)
        
        if 'Amount' in feature_names:
            amount_idx = feature_names.index('Amount')
            amounts = X.iloc[:, amount_idx] if hasattr(X, 'iloc') else X[:, amount_idx]
            
            # Divide into quartiles
            quartiles = np.percentile(amounts, [25, 50, 75])
            
            amount_bins = ['Q1 (Low)', 'Q2', 'Q3', 'Q4 (High)']
            amount_ranges = [
                (amounts <= quartiles[0]),
                (amounts > quartiles[0]) & (amounts <= quartiles[1]),
                (amounts > quartiles[1]) & (amounts <= quartiles[2]),
                (amounts > quartiles[2])
            ]
            
            print(f"\n{'Amount Group':<15} {'Total':<10} {'FP Rate':<12} {'FN Rate':<12} {'Avg Prob':<12}")
            print("-" * 65)
            
            amount_bias_data = []
            for bin_name, mask in zip(amount_bins, amount_ranges):
                total = np.sum(mask)
                if total > 0:
                    fp_rate = np.sum((y_true == 0) & (y_pred == 1) & mask) / max(np.sum((y_true == 0) & mask), 1)
                    fn_rate = np.sum((y_true == 1) & (y_pred == 0) & mask) / max(np.sum((y_true == 1) & mask), 1)
                    avg_prob = np.mean(y_pred_proba[mask])
                    
                    print(f"{bin_name:<15} {total:<10} {fp_rate:<12.2%} {fn_rate:<12.2%} {avg_prob:<12.2%}")
                    
                    amount_bias_data.append({
                        'group': bin_name,
                        'total': int(total),
                        'fp_rate': float(fp_rate),
                        'fn_rate': float(fn_rate),
                        'avg_prob': float(avg_prob)
                    })
            
            # Check for significant bias
            fp_rates = [d['fp_rate'] for d in amount_bias_data]
            if max(fp_rates) > 2 * min(fp_rates) and min(fp_rates) > 0:
                print("\n  WARNING: Significant amount bias detected!")
                print(f"  High-amount transactions have {max(fp_rates)/min(fp_rates):.1f}x higher FP rate")
                bias_results['amount_bias'] = 'HIGH'
            else:
                bias_results['amount_bias'] = 'LOW'
        
        # 2. Temporal bias
        print("\n4.2 TEMPORAL BIAS ANALYSIS")
        print("-" * 50)
        
        time_feature = None
        for name in ['is_night', 'is_night_transaction', 'hour_of_day']:
            if name in feature_names:
                time_feature = name
                break
        
        if time_feature:
            time_idx = feature_names.index(time_feature)
            time_vals = X.iloc[:, time_idx] if hasattr(X, 'iloc') else X[:, time_idx]
            
            if 'night' in time_feature:
                groups = [('Day', time_vals == 0), ('Night', time_vals == 1)]
            else:
                groups = [
                    ('Morning (6-12)', (time_vals >= 6) & (time_vals < 12)),
                    ('Afternoon (12-18)', (time_vals >= 12) & (time_vals < 18)),
                    ('Evening (18-24)', (time_vals >= 18) | (time_vals < 6))
                ]
            
            print(f"\n{'Time Group':<20} {'FP Rate':<12} {'FN Rate':<12}")
            print("-" * 50)
            
            for name, mask in groups:
                if np.sum(mask) > 0:
                    fp_rate = np.sum((y_true == 0) & (y_pred == 1) & mask) / max(np.sum((y_true == 0) & mask), 1)
                    fn_rate = np.sum((y_true == 1) & (y_pred == 0) & mask) / max(np.sum((y_true == 1) & mask), 1)
                    print(f"{name:<20} {fp_rate:<12.2%} {fn_rate:<12.2%}")
        
        # 3. Probability calibration bias
        print("\n4.3 PROBABILITY CALIBRATION ANALYSIS")
        print("-" * 50)
        
        prob_bins = [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
        
        print(f"\n{'Prob Range':<15} {'Predicted':<12} {'Actual':<12} {'Calibration':<15}")
        print("-" * 55)
        
        for low, high in prob_bins:
            mask = (y_pred_proba >= low) & (y_pred_proba < high)
            if np.sum(mask) > 10:  # Need sufficient samples
                predicted_rate = (low + high) / 2
                actual_rate = np.mean(y_true[mask])
                
                if predicted_rate > 0:
                    calibration = actual_rate / predicted_rate
                    calibration_status = "OK" if 0.7 <= calibration <= 1.3 else "MISCALIBRATED"
                else:
                    calibration = 0
                    calibration_status = "N/A"
                
                print(f"{low:.0%}-{high:.0%}         {predicted_rate:<12.1%} {actual_rate:<12.1%} {calibration_status:<15}")
        
        self.bias_assessment = bias_results
        return bias_results
    
    # =========================================================================
    # ETHICAL & OPERATIONAL RISKS
    # =========================================================================
    
    def _analyze_ethical_operational_risks(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        fp_analysis: Dict,
        fn_analysis: Dict,
        bias_analysis: Dict
    ) -> Dict:
        """
        Analyze ethical and operational risks of the fraud detection system.
        """
        print(f"""
================================================================================
5. ETHICAL & OPERATIONAL RISK ANALYSIS
================================================================================
        """)
        
        risks = []
        
        # =====================================================================
        # ETHICAL RISKS
        # =====================================================================
        
        print("5.1 ETHICAL RISKS")
        print("-" * 50)
        
        print("""
+----------------------+------------------------------------------------------+
| Risk Category        | Description & Implications                           |
+----------------------+------------------------------------------------------+
| DISCRIMINATION       | Model may systematically disadvantage certain groups |
|                      | - Proxy variables (zip code -> race/income)          |
|                      | - Historical bias in training data                   |
|                      | - Legal: ECOA, Fair Lending, GDPR Art. 22           |
+----------------------+------------------------------------------------------+
| FALSE ACCUSATIONS    | Legitimate customers flagged as fraudsters           |
|                      | - Reputational harm to customer                      |
|                      | - Psychological stress                               |
|                      | - Potential legal liability                          |
+----------------------+------------------------------------------------------+
| PRIVACY CONCERNS     | Extensive data collection for fraud detection        |
|                      | - Behavioral profiling                               |
|                      | - Location tracking                                  |
|                      | - Data breach risks                                  |
+----------------------+------------------------------------------------------+
| ALGORITHMIC OPACITY  | Customers cannot understand why blocked              |
|                      | - "Right to explanation" (GDPR Art. 22)              |
|                      | - Undermines trust                                   |
|                      | - Appeal process difficulties                        |
+----------------------+------------------------------------------------------+
| AUTOMATION BIAS      | Over-reliance on model decisions                     |
|                      | - Human reviewers defer to algorithm                 |
|                      | - Reduces critical thinking                          |
|                      | - Errors perpetuated at scale                        |
+----------------------+------------------------------------------------------+
        """)
        
        # Assess specific risks based on analysis
        if fp_analysis['count'] > 0:
            fp_rate = fp_analysis['count'] / len(y_true)
            if fp_rate > 0.05:
                risks.append({
                    'type': 'ETHICAL',
                    'name': 'High False Accusation Rate',
                    'severity': 'HIGH',
                    'description': f'{fp_rate:.1%} of transactions falsely accused of fraud',
                    'mitigation': 'Raise upper threshold, improve model precision'
                })
        
        if bias_analysis.get('amount_bias') == 'HIGH':
            risks.append({
                'type': 'ETHICAL',
                'name': 'Amount-Based Discrimination',
                'severity': 'MEDIUM',
                'description': 'Higher-value transactions disproportionately flagged',
                'mitigation': 'Review amount feature weight, consider relative thresholds'
            })
        
        # =====================================================================
        # OPERATIONAL RISKS
        # =====================================================================
        
        print("\n5.2 OPERATIONAL RISKS")
        print("-" * 50)
        
        print("""
+----------------------+------------------------------------------------------+
| Risk Category        | Description & Implications                           |
+----------------------+------------------------------------------------------+
| MODEL DECAY          | Performance degrades over time                       |
|                      | - Fraud patterns evolve                              |
|                      | - Customer behavior changes                          |
|                      | - Concept drift                                      |
|                      | Mitigation: Regular retraining, monitoring           |
+----------------------+------------------------------------------------------+
| ADVERSARIAL ATTACKS  | Fraudsters learn to evade detection                  |
|                      | - Probe attacks to learn thresholds                  |
|                      | - Feature manipulation                               |
|                      | - Model inversion attacks                            |
|                      | Mitigation: Ensemble methods, feature rotation       |
+----------------------+------------------------------------------------------+
| SINGLE POINT OF      | Over-reliance on ML model                            |
| FAILURE              | - Model failure = fraud gets through                 |
|                      | - No fallback mechanism                              |
|                      | Mitigation: Rule-based backup, human review layer    |
+----------------------+------------------------------------------------------+
| SCALE MISMATCH       | Model trained on sample, deployed on population      |
|                      | - Different fraud rates                              |
|                      | - Different transaction patterns                     |
|                      | Mitigation: Calibration, population-level testing    |
+----------------------+------------------------------------------------------+
| REGULATORY           | Non-compliance with regulations                      |
| COMPLIANCE           | - PCI-DSS requirements                               |
|                      | - GDPR right to explanation                          |
|                      | - Fair lending laws                                  |
|                      | Mitigation: Explainability, audit trails, testing    |
+----------------------+------------------------------------------------------+
        """)
        
        # Assess specific operational risks
        if fn_analysis.get('total_amount_missed', 0) > 10000:
            risks.append({
                'type': 'OPERATIONAL',
                'name': 'Significant Financial Exposure',
                'severity': 'CRITICAL',
                'description': f"${fn_analysis['total_amount_missed']:,.2f} in fraud missed",
                'mitigation': 'Lower threshold, add anomaly detection layer'
            })
        
        if fn_analysis.get('avg_probability', 0) > 0.4:
            risks.append({
                'type': 'OPERATIONAL',
                'name': 'Near-Miss Fraud',
                'severity': 'HIGH',
                'description': 'Many missed frauds had high probabilities',
                'mitigation': 'Review threshold, consider lower cutoff'
            })
        
        # Print identified risks
        print("\n5.3 IDENTIFIED RISKS FOR THIS MODEL")
        print("-" * 50)
        
        if risks:
            for i, risk in enumerate(risks, 1):
                print(f"""
Risk #{i}: {risk['name']}
  Type: {risk['type']}
  Severity: {risk['severity']}
  Description: {risk['description']}
  Mitigation: {risk['mitigation']}
                """)
        else:
            print("\nNo critical risks identified based on current analysis.")
            print("Continue monitoring for emerging issues.")
        
        return {
            'risks': risks,
            'ethical_concerns': [r for r in risks if r['type'] == 'ETHICAL'],
            'operational_concerns': [r for r in risks if r['type'] == 'OPERATIONAL']
        }
    
    # =========================================================================
    # MITIGATION STRATEGIES
    # =========================================================================
    
    def _generate_mitigation_strategies(
        self,
        fp_analysis: Dict,
        fn_analysis: Dict,
        bias_analysis: Dict,
        risk_analysis: Dict
    ):
        """Generate concrete mitigation strategies for identified issues."""
        
        print(f"""
================================================================================
6. MITIGATION STRATEGIES
================================================================================

Based on the analysis, here are concrete strategies to address identified issues:
        """)
        
        # =====================================================================
        # FALSE POSITIVE MITIGATION
        # =====================================================================
        
        print("\n6.1 REDUCING FALSE POSITIVES")
        print("-" * 50)
        
        fp_strategies = [
            {
                'strategy': 'Threshold Optimization',
                'description': 'Raise the upper threshold for auto-blocking',
                'implementation': 'If FP rate > 5%, consider raising threshold from 0.7 to 0.8',
                'expected_impact': '20-30% reduction in false positives',
                'trade_off': 'May miss some fraud (lower recall)'
            },
            {
                'strategy': 'Customer Context Integration',
                'description': 'Include customer history in decision',
                'implementation': 'Weight predictions by customer tenure, past behavior',
                'expected_impact': '15-25% FP reduction for established customers',
                'trade_off': 'New customers still have higher FP rates'
            },
            {
                'strategy': 'Multi-Stage Review',
                'description': 'Add human review for borderline cases',
                'implementation': 'Route 0.5-0.8 probability to analysts instead of auto-block',
                'expected_impact': '40-60% reduction in customer-facing FPs',
                'trade_off': 'Increased operational cost'
            },
            {
                'strategy': 'Fast Appeal Process',
                'description': 'Allow quick customer verification',
                'implementation': 'SMS/email verification within 2 minutes',
                'expected_impact': 'Reduces customer friction without changing model',
                'trade_off': 'Some fraud may verify (account takeover risk)'
            },
            {
                'strategy': 'Feedback Loop',
                'description': 'Learn from FP cases',
                'implementation': 'Log confirmed FPs, retrain model quarterly',
                'expected_impact': 'Continuous improvement over time',
                'trade_off': 'Requires labeled data collection'
            }
        ]
        
        for i, s in enumerate(fp_strategies, 1):
            print(f"""
  Strategy {i}: {s['strategy']}
    Description: {s['description']}
    Implementation: {s['implementation']}
    Expected Impact: {s['expected_impact']}
    Trade-off: {s['trade_off']}
            """)
        
        # =====================================================================
        # FALSE NEGATIVE MITIGATION
        # =====================================================================
        
        print("\n6.2 CATCHING MORE FRAUD (Reducing False Negatives)")
        print("-" * 50)
        
        fn_strategies = [
            {
                'strategy': 'Anomaly Detection Layer',
                'description': 'Add unsupervised model for novel fraud',
                'implementation': 'Isolation Forest as pre-filter, catches unknown patterns',
                'expected_impact': '10-20% more fraud caught',
                'trade_off': 'Higher FP rate from anomaly false alarms'
            },
            {
                'strategy': 'Velocity Features',
                'description': 'Track transaction frequency per customer',
                'implementation': 'Add features: txn_count_1hr, txn_count_24hr, amount_24hr',
                'expected_impact': 'Catches burst fraud patterns',
                'trade_off': 'Requires real-time feature computation'
            },
            {
                'strategy': 'Lower Risk Threshold',
                'description': 'Reduce threshold for review queue',
                'implementation': 'Lower review threshold from 0.3 to 0.2',
                'expected_impact': 'Catch 10-15% more fraud in review',
                'trade_off': 'Higher review volume'
            },
            {
                'strategy': 'Ensemble Methods',
                'description': 'Combine multiple models',
                'implementation': 'Flag if ANY of LR, RF, IF flags transaction',
                'expected_impact': 'Reduces blind spots of any single model',
                'trade_off': 'Higher FP rate, more complexity'
            },
            {
                'strategy': 'Rule-Based Override',
                'description': 'Hard rules for known fraud patterns',
                'implementation': 'Block: new_device AND high_amount AND night',
                'expected_impact': 'Catches specific known patterns',
                'trade_off': 'Rules can be evaded once known'
            }
        ]
        
        for i, s in enumerate(fn_strategies, 1):
            print(f"""
  Strategy {i}: {s['strategy']}
    Description: {s['description']}
    Implementation: {s['implementation']}
    Expected Impact: {s['expected_impact']}
    Trade-off: {s['trade_off']}
            """)
        
        # =====================================================================
        # BIAS MITIGATION
        # =====================================================================
        
        print("\n6.3 ADDRESSING PREDICTION BIAS")
        print("-" * 50)
        
        bias_strategies = [
            {
                'strategy': 'Fairness Constraints',
                'description': 'Enforce equal error rates across groups',
                'implementation': 'Use fairness-constrained optimization during training',
                'expected_impact': 'Equalizes FP rates across demographics',
                'trade_off': 'May reduce overall accuracy'
            },
            {
                'strategy': 'Bias Audit',
                'description': 'Regular testing for disparate impact',
                'implementation': 'Monthly analysis by amount, geography, time',
                'expected_impact': 'Early detection of emerging bias',
                'trade_off': 'Requires ongoing monitoring resources'
            },
            {
                'strategy': 'Relative Thresholds',
                'description': 'Adjust thresholds by group characteristics',
                'implementation': 'Higher threshold for high-value transactions',
                'expected_impact': 'Reduces amount-based discrimination',
                'trade_off': 'More complex decision logic'
            },
            {
                'strategy': 'Remove Proxy Variables',
                'description': 'Identify and remove features that proxy protected classes',
                'implementation': 'Analyze feature correlations with sensitive attributes',
                'expected_impact': 'Reduces indirect discrimination',
                'trade_off': 'May reduce predictive power'
            }
        ]
        
        for i, s in enumerate(bias_strategies, 1):
            print(f"""
  Strategy {i}: {s['strategy']}
    Description: {s['description']}
    Implementation: {s['implementation']}
    Expected Impact: {s['expected_impact']}
    Trade-off: {s['trade_off']}
            """)
        
        # =====================================================================
        # PRIORITY ACTION ITEMS
        # =====================================================================
        
        print("\n6.4 PRIORITY ACTION ITEMS")
        print("-" * 50)
        
        print("""
Based on this analysis, prioritize these actions:

IMMEDIATE (This Week):
  1. Review all HIGH PRIORITY false positives manually
  2. Investigate CRITICAL false negatives for new fraud patterns
  3. Implement fast appeal process for blocked customers

SHORT-TERM (This Month):
  4. Optimize decision thresholds based on cost analysis
  5. Add velocity features if not present
  6. Set up monthly bias audit process

LONG-TERM (This Quarter):
  7. Implement ensemble approach (LR + RF + IF)
  8. Build customer context features
  9. Establish model retraining pipeline
 10. Document all decisions for regulatory compliance
        """)


# =============================================================================
# DEMONSTRATION
# =============================================================================

def run_demonstration():
    """Demonstrate the error analysis system."""
    
    print("\n" + "=" * 80)
    print("ERROR ANALYSIS DEMONSTRATION")
    print("=" * 80)
    
    # Create synthetic data with known issues
    np.random.seed(42)
    n_samples = 5000
    fraud_rate = 0.03
    
    n_fraud = int(n_samples * fraud_rate)
    n_normal = n_samples - n_fraud
    
    # Features
    feature_names = ['Amount', 'Time', 'V1', 'V2', 'V3', 'is_night', 'total_missing_fields']
    
    # Normal transactions
    normal_data = np.column_stack([
        np.random.exponential(80, n_normal),  # Amount
        np.random.randint(0, 172800, n_normal),  # Time
        np.random.normal(0, 1, n_normal),  # V1
        np.random.normal(0, 1, n_normal),  # V2
        np.random.normal(0, 1, n_normal),  # V3
        np.random.choice([0, 1], n_normal, p=[0.85, 0.15]),  # is_night
        np.random.choice([0, 1, 2], n_normal, p=[0.9, 0.08, 0.02])  # missing
    ])
    
    # Fraud transactions
    fraud_data = np.column_stack([
        np.random.exponential(200, n_fraud) + 50,  # Higher amounts
        np.random.randint(0, 172800, n_fraud),  # Time
        np.random.normal(-2, 1.5, n_fraud),  # V1 shifted
        np.random.normal(1, 1, n_fraud),  # V2 shifted
        np.random.normal(0, 2, n_fraud),  # V3 higher variance
        np.random.choice([0, 1], n_fraud, p=[0.4, 0.6]),  # More night
        np.random.choice([0, 1, 2, 3], n_fraud, p=[0.5, 0.3, 0.15, 0.05])  # More missing
    ])
    
    X = np.vstack([normal_data, fraud_data])
    y = np.array([0] * n_normal + [1] * n_fraud)
    
    # Shuffle
    idx = np.random.permutation(len(y))
    X = X[idx]
    y = y[idx]
    
    X_df = pd.DataFrame(X, columns=feature_names)
    
    # Create "predictions" with intentional errors
    # Simulate model that has some FPs (high amount normal) and FNs (low amount fraud)
    np.random.seed(123)
    y_pred_proba = np.clip(
        0.3 + 0.4 * (X[:, 0] / 500) +  # Amount effect
        0.3 * (y == 1) +                # Base fraud probability
        np.random.normal(0, 0.15, len(y)),  # Noise
        0, 1
    )
    
    threshold = 0.5
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Run analysis
    analyzer = ErrorAnalyzer()
    results = analyzer.analyze_errors(y, y_pred, y_pred_proba, X_df, feature_names)
    
    return analyzer, results


if __name__ == "__main__":
    analyzer, results = run_demonstration()
