"""
Explainability Engine for Fraud Detection
==========================================

This module provides human-readable explanations for fraud predictions.

Key Features:
1. Feature contribution analysis
2. Direction of impact (increases/decreases risk)
3. Natural language explanations for non-technical users
4. Consistent, concise, decision-oriented output
5. Multiple output formats (text, JSON, HTML)

Design Principles:
- Explanations should be understandable by business analysts, not just data scientists
- Focus on actionable insights ("why was this flagged?")
- Consistent structure across all predictions
- Concise but complete (no jargon, no unnecessary detail)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum


class RiskDirection(Enum):
    """Direction of risk impact."""
    INCREASES = "increases"
    DECREASES = "decreases"
    NEUTRAL = "neutral"


@dataclass
class FeatureContribution:
    """Represents a single feature's contribution to the prediction."""
    feature_name: str
    feature_value: Any
    contribution_score: float
    direction: RiskDirection
    importance_rank: int
    human_readable_value: str
    explanation: str


@dataclass
class FraudExplanation:
    """Complete explanation for a fraud prediction."""
    transaction_id: str
    risk_score: float
    risk_category: str
    decision: str
    top_contributors: List[FeatureContribution]
    summary: str
    detailed_explanation: str
    recommendations: List[str]


class ExplainabilityEngine:
    """
    Generates human-readable explanations for fraud predictions.
    
    EXPLANATION PHILOSOPHY:
    =======================
    
    1. WHAT makes this suspicious?
       - Top contributing features
       - How each feature compares to normal
       
    2. WHY does each factor matter?
       - Business context for each feature
       - Direction and magnitude of impact
       
    3. WHAT should be done?
       - Clear action recommendation
       - Investigation guidance
    """
    
    def __init__(self):
        # Feature metadata for human-readable explanations
        self.feature_metadata = self._initialize_feature_metadata()
        
        # Explanation templates
        self.templates = self._initialize_templates()
    
    def _initialize_feature_metadata(self) -> Dict:
        """
        Define human-readable descriptions and thresholds for each feature.
        
        This mapping translates technical features into business concepts.
        """
        return {
            # Transaction characteristics
            'Amount': {
                'display_name': 'Transaction Amount',
                'category': 'Transaction',
                'unit': '$',
                'high_threshold': 500,
                'very_high_threshold': 2000,
                'description': 'The monetary value of the transaction',
                'risk_explanation': {
                    'high': 'Large transactions carry higher fraud risk as they represent greater potential loss.',
                    'low': 'Small transactions are typically lower risk.'
                }
            },
            'Amount_log': {
                'display_name': 'Transaction Size (Log Scale)',
                'category': 'Transaction',
                'unit': '',
                'description': 'Logarithmic scale of transaction amount',
                'risk_explanation': {
                    'high': 'Transaction size is significantly above normal patterns.',
                    'low': 'Transaction size is within normal range.'
                }
            },
            'Time': {
                'display_name': 'Transaction Time',
                'category': 'Temporal',
                'unit': 'seconds',
                'description': 'Time elapsed since first transaction in dataset',
                'risk_explanation': {
                    'high': 'Transaction occurred during unusual hours.',
                    'low': 'Transaction occurred during normal business hours.'
                }
            },
            'is_night': {
                'display_name': 'Night Transaction',
                'category': 'Temporal',
                'unit': 'boolean',
                'description': 'Whether transaction occurred between midnight and 6 AM',
                'risk_explanation': {
                    'high': 'Night-time transactions have 2-3x higher fraud rates.',
                    'low': 'Day-time transaction follows normal patterns.'
                }
            },
            'is_night_transaction': {
                'display_name': 'Night Transaction',
                'category': 'Temporal',
                'unit': 'boolean',
                'description': 'Whether transaction occurred between midnight and 6 AM',
                'risk_explanation': {
                    'high': 'Night-time transactions have 2-3x higher fraud rates.',
                    'low': 'Day-time transaction follows normal patterns.'
                }
            },
            'hour_of_day': {
                'display_name': 'Hour of Day',
                'category': 'Temporal',
                'unit': 'hour',
                'description': 'Hour when transaction occurred (0-23)',
                'risk_explanation': {
                    'high': 'Transaction at unusual hour for this customer.',
                    'low': 'Transaction at typical hour.'
                }
            },
            # PCA features (V1-V28) - anonymized but we provide context
            **{f'V{i}': {
                'display_name': f'Behavioral Pattern {i}',
                'category': 'Behavioral',
                'unit': 'score',
                'description': f'Anonymous feature capturing transaction behavior pattern #{i}',
                'risk_explanation': {
                    'high': f'Pattern {i} shows deviation from normal behavior.',
                    'low': f'Pattern {i} is within normal range.'
                }
            } for i in range(1, 29)},
            # Derived features
            'amount_zscore': {
                'display_name': 'Amount Unusualness',
                'category': 'Statistical',
                'unit': 'z-score',
                'description': 'How unusual the amount is compared to typical transactions',
                'risk_explanation': {
                    'high': 'Transaction amount is statistically unusual.',
                    'low': 'Transaction amount is typical.'
                }
            },
            'is_amount_outlier': {
                'display_name': 'Unusual Amount Flag',
                'category': 'Statistical',
                'unit': 'boolean',
                'description': 'Whether transaction amount is a statistical outlier',
                'risk_explanation': {
                    'high': 'Amount is a significant outlier from normal patterns.',
                    'low': 'Amount falls within expected range.'
                }
            },
            'total_missing_fields': {
                'display_name': 'Missing Information Count',
                'category': 'Data Quality',
                'unit': 'count',
                'description': 'Number of data fields with missing values',
                'risk_explanation': {
                    'high': 'Multiple missing fields may indicate incomplete or fraudulent data.',
                    'low': 'Complete transaction data is a positive indicator.'
                }
            },
            'V1_V2_interaction': {
                'display_name': 'Behavior Interaction Pattern',
                'category': 'Behavioral',
                'unit': 'score',
                'description': 'Combined behavioral pattern from multiple signals',
                'risk_explanation': {
                    'high': 'Combined behavior patterns suggest anomalous activity.',
                    'low': 'Combined behavior patterns are consistent with normal transactions.'
                }
            },
            'risk_indicator_count': {
                'display_name': 'Risk Signals Count',
                'category': 'Composite',
                'unit': 'count',
                'description': 'Number of individual risk indicators triggered',
                'risk_explanation': {
                    'high': 'Multiple risk signals are present.',
                    'low': 'Few or no risk signals detected.'
                }
            }
        }
    
    def _initialize_templates(self) -> Dict:
        """Initialize explanation templates for different scenarios."""
        return {
            'high_risk_header': "This transaction has been flagged as HIGH RISK due to multiple concerning factors.",
            'review_header': "This transaction requires REVIEW due to some unusual characteristics.",
            'normal_header': "This transaction appears to be LOW RISK based on analyzed factors.",
            
            'feature_increase': "{feature_name} ({value}) increases fraud risk",
            'feature_decrease': "{feature_name} ({value}) decreases fraud risk",
            
            'action_block': "RECOMMENDED ACTION: Block transaction and initiate investigation.",
            'action_review': "RECOMMENDED ACTION: Review transaction before approval.",
            'action_approve': "RECOMMENDED ACTION: Approve transaction with standard monitoring."
        }
    
    def calculate_feature_contributions(
        self,
        model,
        feature_names: List[str],
        feature_values: np.ndarray,
        prediction_proba: float
    ) -> List[FeatureContribution]:
        """
        Calculate contribution of each feature to the prediction.
        
        CONTRIBUTION CALCULATION:
        =========================
        For Logistic Regression:
            contribution = coefficient * scaled_feature_value
            
        For Random Forest:
            contribution = feature_importance * (value - mean) / std
            
        For any model with coefficients or feature_importances_:
            We approximate using these attributes
        """
        contributions = []
        
        # Get model coefficients or feature importances
        if hasattr(model, 'coef_'):
            # Logistic Regression
            weights = model.coef_[0]
        elif hasattr(model, 'feature_importances_'):
            # Tree-based models
            weights = model.feature_importances_
        else:
            # Fallback: use feature values as proxy
            weights = np.ones(len(feature_names))
        
        # Calculate contribution for each feature
        for i, (name, value, weight) in enumerate(zip(feature_names, feature_values, weights)):
            # Calculate contribution score
            contribution = float(value * weight)
            
            # Determine direction
            if contribution > 0.01:
                direction = RiskDirection.INCREASES
            elif contribution < -0.01:
                direction = RiskDirection.DECREASES
            else:
                direction = RiskDirection.NEUTRAL
            
            # Get human-readable value
            human_value = self._format_feature_value(name, value)
            
            # Generate explanation
            explanation = self._generate_feature_explanation(name, value, direction)
            
            contributions.append(FeatureContribution(
                feature_name=name,
                feature_value=value,
                contribution_score=abs(contribution),
                direction=direction,
                importance_rank=0,  # Will be set after sorting
                human_readable_value=human_value,
                explanation=explanation
            ))
        
        # Sort by absolute contribution and assign ranks
        contributions.sort(key=lambda x: x.contribution_score, reverse=True)
        for i, contrib in enumerate(contributions):
            contrib.importance_rank = i + 1
        
        return contributions
    
    def _format_feature_value(self, feature_name: str, value: float) -> str:
        """Format feature value for human readability."""
        metadata = self.feature_metadata.get(feature_name, {})
        unit = metadata.get('unit', '')
        
        if feature_name == 'Amount':
            return f"${value:,.2f}"
        elif feature_name == 'Time':
            hours = value / 3600
            return f"{hours:.1f} hours"
        elif 'is_' in feature_name or unit == 'boolean':
            return "Yes" if value > 0.5 else "No"
        elif unit == 'count':
            return f"{int(value)}"
        elif unit == 'z-score':
            return f"{value:.2f} standard deviations"
        elif unit == 'hour':
            return f"{int(value)}:00"
        else:
            return f"{value:.4f}"
    
    def _generate_feature_explanation(
        self, 
        feature_name: str, 
        value: float, 
        direction: RiskDirection
    ) -> str:
        """Generate natural language explanation for a feature."""
        metadata = self.feature_metadata.get(feature_name, {})
        display_name = metadata.get('display_name', feature_name)
        risk_explanation = metadata.get('risk_explanation', {})
        
        if direction == RiskDirection.INCREASES:
            base_explanation = risk_explanation.get('high', f'{display_name} is elevated.')
        elif direction == RiskDirection.DECREASES:
            base_explanation = risk_explanation.get('low', f'{display_name} is normal.')
        else:
            base_explanation = f'{display_name} has minimal impact on risk assessment.'
        
        return base_explanation
    
    def generate_explanation(
        self,
        transaction_id: str,
        transaction_data: Dict,
        risk_score: float,
        risk_category: str,
        model,
        feature_names: List[str],
        feature_values: np.ndarray,
        top_n: int = 5
    ) -> FraudExplanation:
        """
        Generate a complete, human-readable explanation for a fraud prediction.
        
        Parameters:
        -----------
        transaction_id : str
            Unique identifier for the transaction
        transaction_data : dict
            Original transaction data (for display)
        risk_score : float
            Model's fraud probability (0-1)
        risk_category : str
            Risk category (NORMAL, REVIEW, HIGH_RISK)
        model : sklearn model
            Trained model with coef_ or feature_importances_
        feature_names : list
            Names of features used by model
        feature_values : array
            Scaled feature values for this prediction
        top_n : int
            Number of top contributing features to include
        """
        # Calculate all feature contributions
        all_contributions = self.calculate_feature_contributions(
            model, feature_names, feature_values, risk_score
        )
        
        # Get top contributors (only those with meaningful impact)
        top_contributors = [
            c for c in all_contributions[:top_n] 
            if c.direction != RiskDirection.NEUTRAL
        ]
        
        # Determine decision
        if risk_category == 'HIGH_RISK':
            decision = "BLOCK"
            header = self.templates['high_risk_header']
            action = self.templates['action_block']
        elif risk_category == 'REVIEW':
            decision = "REVIEW"
            header = self.templates['review_header']
            action = self.templates['action_review']
        else:
            decision = "APPROVE"
            header = self.templates['normal_header']
            action = self.templates['action_approve']
        
        # Generate summary
        summary = self._generate_summary(
            transaction_id, risk_score, risk_category, top_contributors
        )
        
        # Generate detailed explanation
        detailed_explanation = self._generate_detailed_explanation(
            transaction_data, risk_score, risk_category, 
            top_contributors, header, action
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            risk_category, top_contributors
        )
        
        return FraudExplanation(
            transaction_id=transaction_id,
            risk_score=risk_score,
            risk_category=risk_category,
            decision=decision,
            top_contributors=top_contributors,
            summary=summary,
            detailed_explanation=detailed_explanation,
            recommendations=recommendations
        )
    
    def _generate_summary(
        self,
        transaction_id: str,
        risk_score: float,
        risk_category: str,
        top_contributors: List[FeatureContribution]
    ) -> str:
        """Generate a one-paragraph summary of the prediction."""
        
        # Count factors increasing/decreasing risk
        increasing = [c for c in top_contributors if c.direction == RiskDirection.INCREASES]
        decreasing = [c for c in top_contributors if c.direction == RiskDirection.DECREASES]
        
        if risk_category == 'HIGH_RISK':
            summary = (
                f"Transaction {transaction_id} has been assigned a risk score of {risk_score:.0%}, "
                f"placing it in the HIGH RISK category. "
            )
            if increasing:
                factors = ", ".join([c.feature_name for c in increasing[:3]])
                summary += f"The primary risk factors are: {factors}. "
            summary += "Immediate review is recommended."
            
        elif risk_category == 'REVIEW':
            summary = (
                f"Transaction {transaction_id} has a risk score of {risk_score:.0%}, "
                f"requiring manual review. "
            )
            if increasing:
                summary += f"There are {len(increasing)} factors increasing risk, "
            if decreasing:
                summary += f"and {len(decreasing)} factors decreasing risk. "
            summary += "Human judgment is needed to make a final decision."
            
        else:
            summary = (
                f"Transaction {transaction_id} has a low risk score of {risk_score:.0%}. "
            )
            if decreasing:
                factors = ", ".join([c.feature_name for c in decreasing[:2]])
                summary += f"Positive indicators include: {factors}. "
            summary += "This transaction can be approved."
        
        return summary
    
    def _generate_detailed_explanation(
        self,
        transaction_data: Dict,
        risk_score: float,
        risk_category: str,
        top_contributors: List[FeatureContribution],
        header: str,
        action: str
    ) -> str:
        """Generate a detailed, formatted explanation."""
        
        lines = []
        lines.append("=" * 70)
        lines.append("FRAUD RISK ASSESSMENT REPORT")
        lines.append("=" * 70)
        lines.append("")
        
        # Transaction summary
        lines.append("TRANSACTION DETAILS")
        lines.append("-" * 30)
        if 'Amount' in transaction_data:
            lines.append(f"Amount: ${transaction_data['Amount']:,.2f}")
        if 'Time' in transaction_data:
            hours = transaction_data['Time'] / 3600
            lines.append(f"Time: {hours:.1f} hours from reference")
        lines.append("")
        
        # Risk assessment
        lines.append("RISK ASSESSMENT")
        lines.append("-" * 30)
        lines.append(f"Risk Score: {risk_score:.1%}")
        lines.append(f"Category: {risk_category}")
        lines.append("")
        lines.append(header)
        lines.append("")
        
        # Contributing factors
        lines.append("KEY CONTRIBUTING FACTORS")
        lines.append("-" * 30)
        
        for i, contrib in enumerate(top_contributors, 1):
            direction_symbol = "+" if contrib.direction == RiskDirection.INCREASES else "-"
            direction_word = "INCREASES" if contrib.direction == RiskDirection.INCREASES else "DECREASES"
            
            metadata = self.feature_metadata.get(contrib.feature_name, {})
            display_name = metadata.get('display_name', contrib.feature_name)
            
            lines.append(f"")
            lines.append(f"  {i}. {display_name}")
            lines.append(f"     Value: {contrib.human_readable_value}")
            lines.append(f"     Impact: {direction_symbol} {direction_word} fraud risk")
            lines.append(f"     Reason: {contrib.explanation}")
        
        lines.append("")
        lines.append("-" * 70)
        lines.append(action)
        lines.append("=" * 70)
        
        return "\n".join(lines)
    
    def _generate_recommendations(
        self,
        risk_category: str,
        top_contributors: List[FeatureContribution]
    ) -> List[str]:
        """Generate actionable recommendations based on the assessment."""
        
        recommendations = []
        
        if risk_category == 'HIGH_RISK':
            recommendations.append("Block this transaction immediately.")
            recommendations.append("Initiate fraud investigation protocol.")
            recommendations.append("Contact the cardholder to verify transaction.")
            recommendations.append("Check for related suspicious transactions.")
            
            # Specific recommendations based on contributing factors
            for contrib in top_contributors[:3]:
                if contrib.direction == RiskDirection.INCREASES:
                    if 'Amount' in contrib.feature_name:
                        recommendations.append("Verify the transaction amount with the customer.")
                    elif 'night' in contrib.feature_name.lower():
                        recommendations.append("Confirm customer awareness of late-night activity.")
                    elif 'V' in contrib.feature_name:
                        recommendations.append("Check behavioral patterns against customer history.")
        
        elif risk_category == 'REVIEW':
            recommendations.append("Queue for analyst review within 4 hours.")
            recommendations.append("Compare against customer's historical patterns.")
            recommendations.append("Check for recent account changes or fraud reports.")
            recommendations.append("Decision should be made within business SLA.")
        
        else:
            recommendations.append("Approve transaction with standard monitoring.")
            recommendations.append("Log for routine fraud pattern analysis.")
        
        return recommendations
    
    def format_for_analyst(self, explanation: FraudExplanation) -> str:
        """Format explanation for fraud analyst dashboard."""
        return explanation.detailed_explanation
    
    def format_for_api(self, explanation: FraudExplanation) -> Dict:
        """Format explanation as JSON for API response."""
        return {
            'transaction_id': explanation.transaction_id,
            'risk_score': explanation.risk_score,
            'risk_category': explanation.risk_category,
            'decision': explanation.decision,
            'summary': explanation.summary,
            'top_factors': [
                {
                    'feature': c.feature_name,
                    'value': c.human_readable_value,
                    'direction': c.direction.value,
                    'explanation': c.explanation,
                    'rank': c.importance_rank
                }
                for c in explanation.top_contributors
            ],
            'recommendations': explanation.recommendations
        }
    
    def format_for_customer(self, explanation: FraudExplanation) -> str:
        """
        Format explanation for customer-facing communication.
        
        IMPORTANT: Customer explanations should be:
        - Non-technical
        - Non-accusatory
        - Helpful and actionable
        - Compliant with regulations (don't reveal detection methods)
        """
        if explanation.risk_category == 'HIGH_RISK':
            return (
                f"Your transaction could not be completed at this time for your protection. "
                f"This is a security measure to protect your account. "
                f"Please contact our support team at 1-800-XXX-XXXX to verify this transaction. "
                f"If this was you, we'll process it immediately after verification."
            )
        elif explanation.risk_category == 'REVIEW':
            return (
                f"Your transaction is being processed and may take a few minutes longer than usual. "
                f"This is a routine security check. "
                f"If you don't see a confirmation within 15 minutes, please contact support."
            )
        else:
            return (
                f"Your transaction has been approved. "
                f"Thank you for your purchase."
            )
    
    def generate_batch_explanations(
        self,
        transactions: pd.DataFrame,
        risk_scores: np.ndarray,
        risk_categories: List[str],
        model,
        feature_names: List[str],
        scaled_features: np.ndarray
    ) -> List[FraudExplanation]:
        """Generate explanations for a batch of transactions."""
        
        explanations = []
        
        for i in range(len(transactions)):
            tx_data = transactions.iloc[i].to_dict()
            tx_id = tx_data.get('transaction_id', f'TX-{i:06d}')
            
            explanation = self.generate_explanation(
                transaction_id=tx_id,
                transaction_data=tx_data,
                risk_score=risk_scores[i],
                risk_category=risk_categories[i],
                model=model,
                feature_names=feature_names,
                feature_values=scaled_features[i]
            )
            
            explanations.append(explanation)
        
        return explanations


# =============================================================================
# CONVENIENCE FUNCTIONS FOR QUICK EXPLANATIONS
# =============================================================================

def explain_prediction(
    transaction_data: Dict,
    risk_score: float,
    model,
    feature_names: List[str],
    scaled_values: np.ndarray,
    transaction_id: str = None
) -> str:
    """
    Quick function to generate explanation for a single prediction.
    
    Usage:
    ------
    explanation = explain_prediction(
        transaction_data={'Amount': 1500, 'Time': 3600, ...},
        risk_score=0.85,
        model=trained_model,
        feature_names=['Amount', 'Time', 'V1', ...],
        scaled_values=preprocessed_features[0]
    )
    print(explanation)
    """
    engine = ExplainabilityEngine()
    
    # Determine category
    if risk_score >= 0.7:
        category = 'HIGH_RISK'
    elif risk_score >= 0.3:
        category = 'REVIEW'
    else:
        category = 'NORMAL'
    
    if transaction_id is None:
        transaction_id = f"TX-{np.random.randint(100000, 999999)}"
    
    explanation = engine.generate_explanation(
        transaction_id=transaction_id,
        transaction_data=transaction_data,
        risk_score=risk_score,
        risk_category=category,
        model=model,
        feature_names=feature_names,
        feature_values=scaled_values
    )
    
    return explanation.detailed_explanation


def generate_simple_explanation(
    feature_contributions: Dict[str, float],
    risk_score: float,
    top_n: int = 5
) -> str:
    """
    Generate a simple explanation without requiring the full model.
    
    Parameters:
    -----------
    feature_contributions : dict
        Feature name -> contribution score (positive = increases risk)
    risk_score : float
        Overall risk score (0-1)
    top_n : int
        Number of top features to include
    
    Usage:
    ------
    explanation = generate_simple_explanation(
        feature_contributions={
            'Amount': 0.45,
            'V14': -0.32,
            'V17': 0.28,
            'Time': 0.15
        },
        risk_score=0.82
    )
    """
    engine = ExplainabilityEngine()
    
    # Sort by absolute contribution
    sorted_features = sorted(
        feature_contributions.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:top_n]
    
    # Determine category
    if risk_score >= 0.7:
        category = 'HIGH_RISK'
        header = "HIGH RISK - Transaction flagged for investigation"
    elif risk_score >= 0.3:
        category = 'REVIEW'
        header = "REVIEW REQUIRED - Analyst review recommended"
    else:
        category = 'NORMAL'
        header = "LOW RISK - Transaction appears legitimate"
    
    lines = []
    lines.append("=" * 60)
    lines.append(header)
    lines.append("=" * 60)
    lines.append(f"\nRisk Score: {risk_score:.0%}")
    lines.append("\nTop Contributing Factors:")
    lines.append("-" * 40)
    
    for i, (feature, contribution) in enumerate(sorted_features, 1):
        metadata = engine.feature_metadata.get(feature, {})
        display_name = metadata.get('display_name', feature)
        
        if contribution > 0:
            direction = "+ INCREASES risk"
        else:
            direction = "- DECREASES risk"
        
        lines.append(f"\n  {i}. {display_name}")
        lines.append(f"     Impact: {direction} (score: {abs(contribution):.3f})")
    
    lines.append("\n" + "=" * 60)
    
    return "\n".join(lines)


# =============================================================================
# DEMONSTRATION
# =============================================================================

def run_demonstration():
    """Demonstrate the explainability engine."""
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    
    print("\n" + "=" * 70)
    print("EXPLAINABILITY ENGINE DEMONSTRATION")
    print("=" * 70)
    
    # Create sample model
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic data
    feature_names = ['Amount', 'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 
                     'is_night', 'amount_zscore']
    
    X = np.random.randn(n_samples, len(feature_names))
    X[:, 0] = np.random.exponential(100, n_samples)  # Amount
    X[:, 1] = np.random.randint(0, 172800, n_samples)  # Time
    X[:, 7] = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])  # is_night
    
    # Create target based on features
    y = ((X[:, 0] > 300) & (X[:, 7] == 1) | (X[:, 2] < -2)).astype(int)
    
    # Scale and train
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression(class_weight='balanced', random_state=42)
    model.fit(X_scaled, y)
    
    # Initialize engine
    engine = ExplainabilityEngine()
    
    # Generate explanations for sample transactions
    sample_indices = [0, 100, 500]  # Normal, medium, high risk
    
    for idx in sample_indices:
        # Get prediction
        risk_score = model.predict_proba(X_scaled[idx:idx+1])[0, 1]
        
        if risk_score >= 0.7:
            category = 'HIGH_RISK'
        elif risk_score >= 0.3:
            category = 'REVIEW'
        else:
            category = 'NORMAL'
        
        # Create transaction data dict
        tx_data = {name: X[idx, i] for i, name in enumerate(feature_names)}
        
        # Generate explanation
        explanation = engine.generate_explanation(
            transaction_id=f'TX-{idx:06d}',
            transaction_data=tx_data,
            risk_score=risk_score,
            risk_category=category,
            model=model,
            feature_names=feature_names,
            feature_values=X_scaled[idx]
        )
        
        # Print analyst view
        print("\n")
        print(engine.format_for_analyst(explanation))
        
        # Print customer view
        print("\n" + "-" * 40)
        print("CUSTOMER MESSAGE:")
        print("-" * 40)
        print(engine.format_for_customer(explanation))
        print("\n")
        
        # Print API format
        print("-" * 40)
        print("API RESPONSE (JSON structure):")
        print("-" * 40)
        api_response = engine.format_for_api(explanation)
        for key, value in api_response.items():
            if key == 'top_factors':
                print(f"  {key}:")
                for factor in value[:3]:
                    print(f"    - {factor['feature']}: {factor['direction']} risk")
            elif key == 'recommendations':
                print(f"  {key}:")
                for rec in value[:2]:
                    print(f"    - {rec}")
            else:
                print(f"  {key}: {value}")
    
    return engine


if __name__ == "__main__":
    engine = run_demonstration()
