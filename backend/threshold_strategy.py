"""
Cost-Sensitive Decision Threshold Strategy for Fraud Detection
================================================================

This module implements a business-driven threshold optimization strategy that:
1. Minimizes total business cost (false positives + false negatives)
2. Creates three actionable risk categories: Normal, Review, High Risk
3. Dynamically adjusts thresholds based on cost parameters
4. Balances fraud detection with customer experience

Key Insight: The optimal threshold is NOT always 0.5!
The optimal threshold depends on the RELATIVE COSTS of different errors.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    precision_recall_curve, roc_curve, confusion_matrix,
    precision_score, recall_score, f1_score
)
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


class CostSensitiveThresholdStrategy:
    """
    Business-driven threshold optimization for fraud detection.
    
    THE FUNDAMENTAL PROBLEM:
    ========================
    A fraud model outputs a probability (0-1), but we need a DECISION.
    
    Default approach: If probability > 0.5, classify as fraud
    
    BUT THIS IS WRONG FOR FRAUD DETECTION!
    
    Why? Because errors have ASYMMETRIC COSTS:
    - False Positive (blocking legitimate customer): ~$15-50 cost
      (customer friction, support calls, lost trust)
    - False Negative (missing actual fraud): ~$200-2000+ cost
      (direct financial loss, chargebacks, reputation damage)
    
    Since FN >> FP in cost, we should use a LOWER threshold to catch more fraud,
    accepting more false positives as a tradeoff.
    
    THREE-TIER DECISION FRAMEWORK:
    ==============================
    Instead of binary (fraud/not-fraud), we use three categories:
    
    1. NORMAL (Low Risk): Auto-approve, minimal logging
       - Probability < lower_threshold
       - High confidence this is legitimate
    
    2. REVIEW (Medium Risk): Flag for analyst review
       - lower_threshold <= Probability < upper_threshold
       - Uncertain cases, human judgment needed
    
    3. HIGH RISK: Auto-block or enhanced verification
       - Probability >= upper_threshold
       - High confidence this is fraud
    """
    
    def __init__(
        self,
        cost_false_positive: float = 25.0,
        cost_false_negative: float = 500.0,
        cost_review: float = 5.0,
        review_catch_rate: float = 0.9
    ):
        """
        Initialize the threshold strategy.
        
        Parameters:
        -----------
        cost_false_positive : float
            Cost of blocking a legitimate transaction ($)
            Includes: customer support, lost trust, potential churn
            Typical range: $15-50 for card transactions
            
        cost_false_negative : float
            Cost of missing actual fraud ($)
            Includes: direct loss, chargeback fees, investigation
            Typical range: $200-2000+ depending on transaction size
            
        cost_review : float
            Cost of manual review per transaction ($)
            Includes: analyst time, system overhead
            Typical range: $3-10 per transaction
            
        review_catch_rate : float
            Probability that analyst catches fraud during review
            Typical: 0.85-0.95 (analysts are good but not perfect)
        """
        self.cost_fp = cost_false_positive
        self.cost_fn = cost_false_negative
        self.cost_review = cost_review
        self.review_catch_rate = review_catch_rate
        
        # Thresholds (will be optimized)
        self.lower_threshold = 0.3
        self.upper_threshold = 0.7
        
        # Store optimization results
        self.optimization_results = {}
        
    def explain_cost_framework(self):
        """Print detailed explanation of the cost framework."""
        
        print("""
================================================================================
               COST-SENSITIVE THRESHOLD FRAMEWORK
================================================================================

1. THE ASYMMETRIC COST PROBLEM
==============================

In fraud detection, different types of errors have vastly different costs:

+------------------+--------------------+-------------------------------------+
| Error Type       | What Happened      | Business Cost                       |
+------------------+--------------------+-------------------------------------+
| FALSE POSITIVE   | Blocked legitimate | - Customer frustration ($5-10)      |
| (Type I Error)   | transaction        | - Support call handling ($10-15)    |
|                  |                    | - Potential customer churn ($50+)   |
|                  |                    | - Brand damage (hard to quantify)   |
|                  |                    |                                     |
|                  |                    | TYPICAL TOTAL: $15-50               |
+------------------+--------------------+-------------------------------------+
| FALSE NEGATIVE   | Missed actual      | - Direct financial loss ($50-5000)  |
| (Type II Error)  | fraud              | - Chargeback fees ($25-100)         |
|                  |                    | - Investigation costs ($50-200)     |
|                  |                    | - Regulatory penalties (variable)   |
|                  |                    | - Reputation damage (significant)   |
|                  |                    |                                     |
|                  |                    | TYPICAL TOTAL: $200-2000+           |
+------------------+--------------------+-------------------------------------+

KEY INSIGHT: False Negatives cost 10-50x more than False Positives!


2. OPTIMAL THRESHOLD DERIVATION
===============================

The classical threshold of 0.5 assumes equal costs. The optimal threshold is:

                         Cost_FP
    Optimal Threshold = ---------
                        Cost_FP + Cost_FN

With our parameters:
""")
        optimal = self.cost_fp / (self.cost_fp + self.cost_fn)
        print(f"    Cost of False Positive: ${self.cost_fp:.2f}")
        print(f"    Cost of False Negative: ${self.cost_fn:.2f}")
        print(f"    Cost Ratio (FN/FP): {self.cost_fn/self.cost_fp:.1f}x")
        print(f"")
        print(f"    Theoretical Optimal Threshold = {self.cost_fp} / ({self.cost_fp} + {self.cost_fn})")
        print(f"                                  = {optimal:.4f}")
        print(f"")
        print(f"    This means: Flag as fraud if probability > {optimal:.1%}")
        print("""

This is MUCH LOWER than 0.5 because missing fraud is so costly!


3. THREE-TIER DECISION FRAMEWORK
================================

Binary classification (fraud/not-fraud) is too simplistic.
We introduce three categories to enable nuanced decision-making:

       0                                                             1
       +-------------------+-------------------------+--------------+
       |     NORMAL        |        REVIEW           |  HIGH RISK   |
       |   (Auto-approve)  |    (Analyst review)     | (Auto-block) |
       +-------------------+-------------------------+--------------+
                           ^                         ^
                           |                         |
                    Lower Threshold           Upper Threshold


Category Definitions:
---------------------

NORMAL (Green Zone):
- Probability < Lower Threshold
- Action: Auto-approve with standard logging
- Confidence: High that this is legitimate
- Resource usage: Minimal (no human intervention)
- Example: Regular customer, typical amount, normal time

REVIEW (Yellow Zone):  
- Lower Threshold <= Probability < Upper Threshold
- Action: Queue for analyst review within 4-24 hours
- Confidence: Uncertain, needs human judgment
- Resource usage: Moderate (analyst time)
- Example: Large purchase, slight anomaly, new location

HIGH RISK (Red Zone):
- Probability >= Upper Threshold
- Action: Auto-block OR require step-up authentication
- Confidence: High that this is fraud
- Resource usage: High (investigation, customer contact)
- Example: Multiple red flags, pattern matches known fraud


4. THRESHOLD SELECTION RATIONALE
================================
""")
        
    def calculate_total_cost(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        lower_threshold: float,
        upper_threshold: float
    ) -> Dict:
        """
        Calculate total business cost for given thresholds.
        
        COST CALCULATION:
        =================
        For each transaction, cost depends on its category and true label:
        
        NORMAL zone (prob < lower_threshold):
        - If truly normal: Cost = $0 (correct decision)
        - If truly fraud: Cost = $cost_fn (missed fraud!)
        
        REVIEW zone (lower <= prob < upper):
        - Cost = $cost_review (analyst time)
        - If truly fraud AND analyst misses it: 
          Additional cost = (1 - review_catch_rate) * $cost_fn
        
        HIGH RISK zone (prob >= upper_threshold):
        - If truly fraud: Cost = $0 (caught it!)
        - If truly normal: Cost = $cost_fp (false positive)
        """
        n = len(y_true)
        
        # Categorize predictions
        is_normal = y_pred_proba < lower_threshold
        is_review = (y_pred_proba >= lower_threshold) & (y_pred_proba < upper_threshold)
        is_high_risk = y_pred_proba >= upper_threshold
        
        # Calculate costs for each zone
        # NORMAL zone
        normal_fraud_missed = np.sum(is_normal & (y_true == 1))
        cost_normal = normal_fraud_missed * self.cost_fn
        
        # REVIEW zone
        review_count = np.sum(is_review)
        review_fraud = np.sum(is_review & (y_true == 1))
        # Analyst catches most fraud, but some slip through
        review_fraud_missed = review_fraud * (1 - self.review_catch_rate)
        cost_review_processing = review_count * self.cost_review
        cost_review_missed_fraud = review_fraud_missed * self.cost_fn
        cost_review_total = cost_review_processing + cost_review_missed_fraud
        
        # HIGH RISK zone
        high_risk_normal_blocked = np.sum(is_high_risk & (y_true == 0))
        cost_high_risk = high_risk_normal_blocked * self.cost_fp
        
        # Total cost
        total_cost = cost_normal + cost_review_total + cost_high_risk
        
        # Calculate per-transaction average
        avg_cost = total_cost / n if n > 0 else 0
        
        # Calculate detection metrics
        fraud_caught_high_risk = np.sum(is_high_risk & (y_true == 1))
        fraud_caught_review = review_fraud * self.review_catch_rate
        total_fraud = np.sum(y_true == 1)
        total_fraud_caught = fraud_caught_high_risk + fraud_caught_review
        
        detection_rate = total_fraud_caught / total_fraud if total_fraud > 0 else 0
        
        return {
            'total_cost': total_cost,
            'avg_cost_per_transaction': avg_cost,
            'cost_normal_zone': cost_normal,
            'cost_review_zone': cost_review_total,
            'cost_high_risk_zone': cost_high_risk,
            'n_normal': np.sum(is_normal),
            'n_review': review_count,
            'n_high_risk': np.sum(is_high_risk),
            'fraud_missed_normal': normal_fraud_missed,
            'fraud_caught_review': fraud_caught_review,
            'fraud_caught_high_risk': fraud_caught_high_risk,
            'detection_rate': detection_rate,
            'false_positives': high_risk_normal_blocked,
            'lower_threshold': lower_threshold,
            'upper_threshold': upper_threshold
        }
    
    def optimize_thresholds(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        min_detection_rate: float = 0.90
    ) -> Dict:
        """
        Find optimal thresholds that minimize total cost while meeting detection target.
        
        OPTIMIZATION STRATEGY:
        ======================
        1. Grid search over possible threshold combinations
        2. Constraint: Must achieve minimum detection rate
        3. Objective: Minimize total business cost
        
        Parameters:
        -----------
        y_true : array
            True labels (0 = normal, 1 = fraud)
        y_pred_proba : array
            Predicted fraud probabilities
        min_detection_rate : float
            Minimum required fraud detection rate (e.g., 0.90 = catch 90% of fraud)
            This is a business constraint, not optional
        """
        print(f"\n{'='*70}")
        print("THRESHOLD OPTIMIZATION")
        print(f"{'='*70}")
        print(f"\nObjective: Minimize total cost while catching >= {min_detection_rate:.0%} of fraud")
        print(f"\nCost parameters:")
        print(f"  - False Positive cost: ${self.cost_fp:.2f}")
        print(f"  - False Negative cost: ${self.cost_fn:.2f}")
        print(f"  - Review cost: ${self.cost_review:.2f}")
        print(f"  - Analyst catch rate: {self.review_catch_rate:.0%}")
        
        # Grid search
        best_cost = float('inf')
        best_result = None
        
        # Search space
        lower_thresholds = np.arange(0.05, 0.50, 0.05)
        upper_thresholds = np.arange(0.50, 0.95, 0.05)
        
        print(f"\nSearching {len(lower_thresholds) * len(upper_thresholds)} threshold combinations...")
        
        for lower in lower_thresholds:
            for upper in upper_thresholds:
                if lower >= upper:
                    continue
                    
                result = self.calculate_total_cost(y_true, y_pred_proba, lower, upper)
                
                # Check constraint
                if result['detection_rate'] >= min_detection_rate:
                    if result['total_cost'] < best_cost:
                        best_cost = result['total_cost']
                        best_result = result
        
        if best_result is None:
            print("\nWARNING: Could not find thresholds meeting detection rate constraint.")
            print("Using most aggressive thresholds...")
            best_result = self.calculate_total_cost(y_true, y_pred_proba, 0.1, 0.5)
        
        # Store optimal thresholds
        self.lower_threshold = best_result['lower_threshold']
        self.upper_threshold = best_result['upper_threshold']
        self.optimization_results = best_result
        
        self._print_optimization_results(best_result)
        
        return best_result
    
    def _print_optimization_results(self, result: Dict):
        """Print detailed optimization results."""
        
        print(f"\n{'='*70}")
        print("OPTIMAL THRESHOLD CONFIGURATION")
        print(f"{'='*70}")
        
        lower = result['lower_threshold']
        upper = result['upper_threshold']
        
        print(f"""
+------------------------------------------------------------------------+
|                    OPTIMIZED THRESHOLD RANGES                           |
+------------------------------------------------------------------------+
|                                                                        |
|    0%                                                            100%  |
|    +------------------+------------------------+-------------------+   |
|    |     NORMAL       |        REVIEW          |    HIGH RISK      |   |
|    |   (Auto-approve) |   (Analyst review)     |   (Auto-block)    |   |
|    +------------------+------------------------+-------------------+   |
|    0              {lower:.0%}                   {upper:.0%}             1   |
|                       ^                        ^                       |
|                       |                        |                       |
|              Lower Threshold            Upper Threshold                |
|                 = {lower:.2f}                    = {upper:.2f}                   |
|                                                                        |
+------------------------------------------------------------------------+
        """)
        
        print(f"\n{'='*70}")
        print("CATEGORY BREAKDOWN")
        print(f"{'='*70}")
        
        total = result['n_normal'] + result['n_review'] + result['n_high_risk']
        
        print(f"""
+-----------+-------------+------------------+---------------------------+
| Category  | Threshold   | Transaction Count| Action                    |
+-----------+-------------+------------------+---------------------------+
| NORMAL    | < {lower:.0%}      |{result['n_normal']:>10,} ({result['n_normal']/total*100:>5.1f}%) | Auto-approve              |
| REVIEW    | {lower:.0%} - {upper:.0%}  |{result['n_review']:>10,} ({result['n_review']/total*100:>5.1f}%) | Queue for analyst review  |
| HIGH RISK | >= {upper:.0%}     |{result['n_high_risk']:>10,} ({result['n_high_risk']/total*100:>5.1f}%) | Auto-block + investigate  |
+-----------+-------------+------------------+---------------------------+
| TOTAL     |             |{total:>10,} (100.0%) |                           |
+-----------+-------------+------------------+---------------------------+
        """)
        
        print(f"\n{'='*70}")
        print("FRAUD DETECTION ANALYSIS")
        print(f"{'='*70}")
        
        total_fraud = result['fraud_missed_normal'] + result['fraud_caught_review'] + result['fraud_caught_high_risk']
        
        print(f"""
+------------------+------------------+------------------+-----------------+
| Zone             | Fraud Caught     | Fraud Missed     | Action Taken    |
+------------------+------------------+------------------+-----------------+
| NORMAL           |              0   |{result['fraud_missed_normal']:>10.0f}        | None (missed!)  |
| REVIEW           |{result['fraud_caught_review']:>10.0f}        |{(total_fraud * 0.1 if total_fraud > 0 else 0):>10.0f}        | Analyst catches |
| HIGH RISK        |{result['fraud_caught_high_risk']:>10.0f}        |              0   | Auto-blocked    |
+------------------+------------------+------------------+-----------------+
| TOTAL            |{result['fraud_caught_review'] + result['fraud_caught_high_risk']:>10.0f}        |{result['fraud_missed_normal']:>10.0f}        |                 |
+------------------+------------------+------------------+-----------------+

DETECTION RATE: {result['detection_rate']:.1%} of all fraud caught
        """)
        
        print(f"\n{'='*70}")
        print("COST ANALYSIS")
        print(f"{'='*70}")
        
        print(f"""
+------------------+------------------+--------------------------------------+
| Cost Component   | Amount           | Explanation                          |
+------------------+------------------+--------------------------------------+
| NORMAL zone      | ${result['cost_normal_zone']:>12,.2f}   | Fraud missed * ${self.cost_fn}/fraud     |
| REVIEW zone      | ${result['cost_review_zone']:>12,.2f}   | Review cost + missed fraud           |
| HIGH RISK zone   | ${result['cost_high_risk_zone']:>12,.2f}   | False positives * ${self.cost_fp}/FP   |
+------------------+------------------+--------------------------------------+
| TOTAL COST       | ${result['total_cost']:>12,.2f}   |                                      |
+------------------+------------------+--------------------------------------+
| Per Transaction  | ${result['avg_cost_per_transaction']:>12,.4f}   | Total / {result['n_normal'] + result['n_review'] + result['n_high_risk']:,} transactions          |
+------------------+------------------+--------------------------------------+
        """)
        
        print(f"\n{'='*70}")
        print("FALSE POSITIVE ANALYSIS")
        print(f"{'='*70}")
        
        n_normal_total = result['n_normal'] + result['n_review'] + result['n_high_risk'] - (result['fraud_missed_normal'] + result['fraud_caught_review'] + result['fraud_caught_high_risk'])
        fpr = result['false_positives'] / n_normal_total if n_normal_total > 0 else 0
        
        print(f"""
False Positives (legitimate transactions blocked): {result['false_positives']:,}
False Positive Rate: {fpr:.2%}
Customer Impact: {result['false_positives']:,} customers inconvenienced

MITIGATION STRATEGIES for blocked legitimate customers:
1. Immediate SMS/email notification with approval link
2. One-click approval via mobile app
3. Automatic retry after step-up authentication
4. Fast-track to human agent if customer calls
        """)
    
    def explain_threshold_tuning(self):
        """Explain how threshold tuning reduces false positives while maintaining effectiveness."""
        
        print(f"""
{'='*70}
HOW THRESHOLD TUNING REDUCES FALSE POSITIVES
WITHOUT SACRIFICING FRAUD DETECTION
{'='*70}

THE CHALLENGE:
==============
- Lower threshold = Catch more fraud BUT more false positives
- Higher threshold = Fewer false positives BUT miss more fraud

Seems like an impossible tradeoff, right?

THE SOLUTION: THREE-TIER CATEGORIZATION
=======================================

Instead of a single threshold, we use TWO thresholds to create THREE zones:

Single Threshold Approach (BAD):
--------------------------------
         Threshold = 0.5
              |
    Normal    |    Fraud
    __________|__________
              
Problem: Everything above 0.5 is treated the same whether it's 51% or 99%!


Three-Tier Approach (GOOD):
---------------------------
    Lower = {self.lower_threshold:.0%}        Upper = {self.upper_threshold:.0%}
         |                 |
  Normal |     Review      | High Risk
  _______|_________________|__________
         |                 |
  Auto-  |   Human         | Auto-
  approve|   Review        | block


WHY THIS REDUCES FALSE POSITIVES:
=================================

1. HIGH CONFIDENCE ZONE (>= {self.upper_threshold:.0%})
   - Only auto-block when we're VERY confident
   - These are the clearest fraud cases
   - Very few legitimate transactions score this high
   - FALSE POSITIVE REDUCTION: Massive (only block obvious fraud)

2. REVIEW ZONE ({self.lower_threshold:.0%} - {self.upper_threshold:.0%})
   - Uncertain cases go to human review
   - Analyst can approve legitimate transactions before blocking
   - Catches fraud that would be missed with single high threshold
   - FALSE POSITIVE REDUCTION: Analysts filter out ~95% of FPs

3. NORMAL ZONE (< {self.lower_threshold:.0%})
   - Auto-approve low-risk transactions
   - No customer friction for clear legitimate transactions
   - Vast majority of transactions fall here
   - EFFICIENCY: No resources wasted on obvious non-fraud


MATHEMATICAL DEMONSTRATION:
===========================

Scenario: 10,000 transactions, 2% fraud rate (200 frauds)

OPTION A: Single threshold at 0.5
---------------------------------
- Transactions flagged as fraud: 300
- True positives (actual fraud): 150
- False positives: 150
- Fraud caught: 75% (150/200)
- False positive rate on flagged: 50%

OPTION B: Three-tier with thresholds {self.lower_threshold:.0%} / {self.upper_threshold:.0%}
-------------------------------------------------
- NORMAL zone (< {self.lower_threshold:.0%}): 8,500 transactions
  - Fraud missed: 10 (very low probability fraud)
  
- REVIEW zone ({self.lower_threshold:.0%} - {self.upper_threshold:.0%}): 1,200 transactions
  - Fraud in zone: 90
  - Analyst catches: 85 (95% catch rate)
  - False positives reviewed but APPROVED: 1,100
  
- HIGH RISK zone (>= {self.upper_threshold:.0%}): 300 transactions
  - Actual fraud: 100
  - False positives blocked: 200
  
Results:
- Total fraud caught: 10 + 85 + 100 = 185 (92.5%!)
- False positives BLOCKED: Only 200 (not 1,100 from review zone)
- Customer friction reduced by: 1,100 / 1,300 = 85%


KEY INSIGHT:
============
The REVIEW zone acts as a BUFFER that:
1. Catches fraud that would be missed with high threshold
2. Prevents false positives that would occur with low threshold
3. Uses human judgment for uncertain cases

This achieves HIGHER fraud detection with LOWER false positives!


THRESHOLD SELECTION GUIDANCE:
=============================

+------------------+------------------+------------------+------------------+
| Business Context | Lower Threshold  | Upper Threshold  | Review Volume    |
+------------------+------------------+------------------+------------------+
| Conservative     | 0.15 - 0.25      | 0.60 - 0.70      | High (more       |
| (prioritize      |                  |                  | human review)    |
| catching fraud)  |                  |                  |                  |
+------------------+------------------+------------------+------------------+
| Balanced         | 0.25 - 0.35      | 0.65 - 0.75      | Moderate         |
| (typical)        |                  |                  |                  |
+------------------+------------------+------------------+------------------+
| Customer-First   | 0.35 - 0.45      | 0.75 - 0.85      | Low (minimize    |
| (minimize        |                  |                  | friction)        |
| friction)        |                  |                  |                  |
+------------------+------------------+------------------+------------------+


DYNAMIC THRESHOLDS:
===================

Thresholds can also vary by context:

- Transaction amount: Lower thresholds for high-value transactions
- Customer tenure: Higher thresholds for long-term customers
- Time of day: Lower thresholds during high-fraud hours (2-5 AM)
- Geography: Lower thresholds for high-risk regions

Example dynamic threshold:
    IF amount > $1000:
        lower_threshold = 0.20  # More cautious
    ELIF customer_tenure > 2 years:
        upper_threshold = 0.85  # Trust established customers
    ELSE:
        use default thresholds
        """)
    
    def classify_transactions(
        self,
        probabilities: np.ndarray,
        transaction_data: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Classify transactions into risk categories.
        
        Returns DataFrame with category, action, and explanation.
        """
        n = len(probabilities)
        
        categories = []
        actions = []
        explanations = []
        
        for i, prob in enumerate(probabilities):
            if prob < self.lower_threshold:
                categories.append('NORMAL')
                actions.append('AUTO_APPROVE')
                explanations.append(f'Risk score {prob:.1%} is below threshold {self.lower_threshold:.0%}. Transaction approved automatically.')
            elif prob < self.upper_threshold:
                categories.append('REVIEW')
                actions.append('QUEUE_FOR_REVIEW')
                explanations.append(f'Risk score {prob:.1%} is in uncertain zone ({self.lower_threshold:.0%}-{self.upper_threshold:.0%}). Queued for analyst review.')
            else:
                categories.append('HIGH_RISK')
                actions.append('AUTO_BLOCK')
                explanations.append(f'Risk score {prob:.1%} exceeds threshold {self.upper_threshold:.0%}. Transaction blocked pending investigation.')
        
        result = pd.DataFrame({
            'probability': probabilities,
            'category': categories,
            'action': actions,
            'explanation': explanations
        })
        
        if transaction_data is not None:
            result = pd.concat([transaction_data.reset_index(drop=True), result], axis=1)
        
        return result
    
    def generate_summary_report(self) -> str:
        """Generate a complete summary report of the threshold strategy."""
        
        report = f"""
================================================================================
           THRESHOLD STRATEGY SUMMARY REPORT
================================================================================

CONFIGURATION
-------------
Lower Threshold:    {self.lower_threshold:.0%}
Upper Threshold:    {self.upper_threshold:.0%}
Cost Parameters:
  - False Positive: ${self.cost_fp:.2f}
  - False Negative: ${self.cost_fn:.2f}
  - Review Cost:     ${self.cost_review:.2f}

DECISION RULES
--------------
1. IF risk_score < {self.lower_threshold:.0%}:
   Category: NORMAL
   Action: Auto-approve transaction
   SLA: Immediate

2. IF {self.lower_threshold:.0%} <= risk_score < {self.upper_threshold:.0%}:
   Category: REVIEW  
   Action: Queue for analyst review
   SLA: Review within 4 hours

3. IF risk_score >= {self.upper_threshold:.0%}:
   Category: HIGH_RISK
   Action: Auto-block + notify fraud team
   SLA: Investigate within 1 hour

EXPECTED OUTCOMES
-----------------
- Detection Rate: ~{self.optimization_results.get('detection_rate', 0.9)*100:.0f}% of fraud caught
- False Positive Rate: ~{self.optimization_results.get('false_positives', 0)/ max(1, self.optimization_results.get('n_high_risk', 1))*100:.1f}% in HIGH_RISK zone
- Review Volume: ~{self.optimization_results.get('n_review', 0)/ max(1, sum([self.optimization_results.get('n_normal', 0), self.optimization_results.get('n_review', 0), self.optimization_results.get('n_high_risk', 0)]))*100:.1f}% of transactions

COST EFFICIENCY
---------------
Total Cost: ${self.optimization_results.get('total_cost', 0):,.2f}
Per Transaction: ${self.optimization_results.get('avg_cost_per_transaction', 0):,.4f}

================================================================================
"""
        return report


# =============================================================================
# DEMONSTRATION
# =============================================================================

def run_demonstration():
    """Run a complete demonstration of the threshold strategy."""
    
    print("\n" + "="*70)
    print("COST-SENSITIVE THRESHOLD STRATEGY DEMONSTRATION")
    print("="*70)
    
    # Create sample data
    np.random.seed(42)
    n_samples = 10000
    fraud_rate = 0.02
    
    # Generate realistic probability distribution
    n_fraud = int(n_samples * fraud_rate)
    n_normal = n_samples - n_fraud
    
    # Normal transactions: mostly low scores
    normal_probs = np.random.beta(2, 10, n_normal)  # Skewed toward 0
    normal_labels = np.zeros(n_normal)
    
    # Fraud transactions: higher scores but some are hard to detect
    fraud_probs = np.random.beta(5, 3, n_fraud)  # Skewed toward higher values
    fraud_labels = np.ones(n_fraud)
    
    # Combine
    y_pred_proba = np.concatenate([normal_probs, fraud_probs])
    y_true = np.concatenate([normal_labels, fraud_labels])
    
    # Shuffle
    idx = np.random.permutation(len(y_true))
    y_pred_proba = y_pred_proba[idx]
    y_true = y_true[idx].astype(int)
    
    # Initialize strategy
    strategy = CostSensitiveThresholdStrategy(
        cost_false_positive=25.0,
        cost_false_negative=500.0,
        cost_review=5.0,
        review_catch_rate=0.90
    )
    
    # Explain the framework
    strategy.explain_cost_framework()
    
    # Optimize thresholds
    results = strategy.optimize_thresholds(y_true, y_pred_proba, min_detection_rate=0.90)
    
    # Explain threshold tuning
    strategy.explain_threshold_tuning()
    
    # Generate and print summary
    print(strategy.generate_summary_report())
    
    return strategy, results


if __name__ == "__main__":
    strategy, results = run_demonstration()
