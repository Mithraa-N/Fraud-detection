"""
Feature Engineering Pipeline for Fraud/Anomaly Detection
=========================================================

This module implements a production-grade feature engineering pipeline
specifically designed for transactional fraud detection systems.

Each transformation is justified from both a technical and business-risk perspective.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.base import BaseEstimator, TransformerMixin
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class FraudFeatureEngineeringPipeline:
    """
    A comprehensive feature engineering pipeline for fraud detection.
    
    This pipeline addresses the unique challenges of fraud detection:
    1. Extreme class imbalance (fraud is rare)
    2. Adversarial nature (fraudsters evolve tactics)
    3. Time-sensitive patterns (fraud patterns change over time)
    4. Missing data (incomplete transaction records)
    5. Mixed data types (numerical + categorical)
    """
    
    def __init__(self):
        self.numerical_scaler = None
        self.categorical_encoders = {}
        self.imputers = {}
        self.feature_stats = {}
        self.fitted = False
        
    # =========================================================================
    # SECTION 1: NUMERICAL FEATURE SCALING
    # =========================================================================
    
    def scale_numerical_features(
        self, 
        df: pd.DataFrame, 
        numerical_cols: List[str],
        method: str = 'robust'
    ) -> pd.DataFrame:
        """
        Scale numerical features using appropriate strategy.
        
        BUSINESS JUSTIFICATION:
        -----------------------
        1. **RobustScaler (Recommended for Fraud Detection)**
           - Uses median and IQR instead of mean/std
           - Fraudulent transactions are OUTLIERS by nature
           - Standard scaling would be distorted by fraud cases
           - Preserves the "outlier signal" that indicates fraud
           
        2. **Why not StandardScaler?**
           - Assumes Gaussian distribution (fraud data is heavily skewed)
           - Mean/std are sensitive to extreme values
           - Would "normalize away" the very signals we want to detect
           
        3. **Why not MinMaxScaler?**
           - Extremely sensitive to outliers
           - A single large fraudulent transaction would compress all normal data
           
        RISK PERSPECTIVE:
        - Fraud amounts are often 10-100x normal transactions
        - RobustScaler keeps these anomalies detectable
        - Prevents model from treating extreme values as "normal"
        """
        df = df.copy()
        
        if method == 'robust':
            # RobustScaler: Uses median and IQR - resistant to outliers
            self.numerical_scaler = RobustScaler(
                with_centering=True,
                with_scaling=True,
                quantile_range=(25.0, 75.0)  # IQR
            )
        elif method == 'standard':
            # StandardScaler: Use only for PCA-transformed features (already normalized)
            self.numerical_scaler = StandardScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        
        # Fit and transform
        df[numerical_cols] = self.numerical_scaler.fit_transform(df[numerical_cols])
        
        # Store statistics for monitoring
        self.feature_stats['numerical_scaling'] = {
            'method': method,
            'columns': numerical_cols,
            'center': self.numerical_scaler.center_ if hasattr(self.numerical_scaler, 'center_') else None,
            'scale': self.numerical_scaler.scale_ if hasattr(self.numerical_scaler, 'scale_') else None
        }
        
        return df
    
    # =========================================================================
    # SECTION 2: CATEGORICAL ENCODING STRATEGIES
    # =========================================================================
    
    def encode_categorical_features(
        self,
        df: pd.DataFrame,
        categorical_cols: List[str],
        encoding_config: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Encode categorical variables with fraud-detection-specific strategies.
        
        ENCODING STRATEGY BY CARDINALITY:
        ----------------------------------
        
        1. **Low Cardinality (< 10 categories): One-Hot Encoding**
           - Example: transaction_type, card_type, merchant_category
           - Creates binary columns for each category
           - Preserves independence between categories
           
           BUSINESS JUSTIFICATION:
           - Fraud patterns often target specific categories
           - E.g., "Online" transactions have 3x fraud rate vs "In-Store"
           - One-hot allows model to learn category-specific fraud patterns
           
        2. **Medium Cardinality (10-100): Target Encoding (Fraud Rate)**
           - Example: merchant_id, device_type
           - Replace category with historical fraud rate for that category
           
           BUSINESS JUSTIFICATION:
           - Some merchants have higher fraud rates (compromised terminals)
           - Captures "reputation" of the category
           - E.g., merchant with 5% historical fraud rate is encoded as 0.05
           
           RISK: Data leakage if not done with proper cross-validation
           
        3. **High Cardinality (> 100): Frequency Encoding + Hash Encoding**
           - Example: user_id, card_number, IP_address
           - Frequency: How often this value appears (rare = suspicious)
           - Hash: Reduce dimensionality while preserving uniqueness
           
           BUSINESS JUSTIFICATION:
           - New/rare card numbers are higher risk (stolen cards)
           - Frequent users have established behavior patterns
           - First-time visitors to a merchant = higher risk
        """
        df = df.copy()
        
        if encoding_config is None:
            encoding_config = {}
        
        for col in categorical_cols:
            if col not in df.columns:
                continue
                
            cardinality = df[col].nunique()
            config = encoding_config.get(col, {})
            method = config.get('method', 'auto')
            
            # Auto-detect encoding method based on cardinality
            if method == 'auto':
                if cardinality <= 10:
                    method = 'onehot'
                elif cardinality <= 100:
                    method = 'frequency'  # Safe alternative to target encoding
                else:
                    method = 'frequency'
            
            if method == 'onehot':
                df = self._onehot_encode(df, col)
            elif method == 'frequency':
                df = self._frequency_encode(df, col)
            elif method == 'target':
                # Target encoding requires target column
                target_col = config.get('target_col', 'Class')
                if target_col in df.columns:
                    df = self._target_encode(df, col, target_col)
                else:
                    df = self._frequency_encode(df, col)
                    
        return df
    
    def _onehot_encode(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """One-hot encoding for low cardinality categorical features."""
        dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
        df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
        self.categorical_encoders[col] = {'method': 'onehot', 'categories': list(dummies.columns)}
        return df
    
    def _frequency_encode(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """
        Frequency encoding - replace category with its frequency.
        
        BUSINESS JUSTIFICATION:
        - Rare values are often suspicious (new card, new device)
        - Fraudsters create new accounts/cards frequently
        - Low frequency = higher risk signal
        """
        freq_map = df[col].value_counts(normalize=True).to_dict()
        df[f'{col}_freq'] = df[col].map(freq_map).fillna(0)
        
        # Also create a "rarity" flag
        df[f'{col}_is_rare'] = (df[f'{col}_freq'] < 0.01).astype(int)
        
        df = df.drop(columns=[col])
        self.categorical_encoders[col] = {'method': 'frequency', 'freq_map': freq_map}
        return df
    
    def _target_encode(self, df: pd.DataFrame, col: str, target_col: str) -> pd.DataFrame:
        """
        Target encoding with smoothing to prevent overfitting.
        
        BUSINESS JUSTIFICATION:
        - Directly encodes fraud rate per category
        - High-risk merchants/devices get higher values
        - Smoothing prevents rare categories from getting extreme values
        """
        global_mean = df[target_col].mean()
        
        # Calculate category statistics
        agg = df.groupby(col)[target_col].agg(['mean', 'count'])
        
        # Smoothing factor (higher = more regularization toward global mean)
        smoothing = 10
        
        # Smoothed target encoding
        smooth_mean = (agg['count'] * agg['mean'] + smoothing * global_mean) / (agg['count'] + smoothing)
        
        df[f'{col}_target_enc'] = df[col].map(smooth_mean).fillna(global_mean)
        df = df.drop(columns=[col])
        
        self.categorical_encoders[col] = {
            'method': 'target',
            'encoding_map': smooth_mean.to_dict(),
            'global_mean': global_mean
        }
        return df
    
    # =========================================================================
    # SECTION 3: MISSING VALUE HANDLING
    # =========================================================================
    
    def handle_missing_values(
        self,
        df: pd.DataFrame,
        numerical_cols: List[str],
        categorical_cols: List[str],
        strategy: str = 'fraud_aware'
    ) -> pd.DataFrame:
        """
        Handle missing values with fraud-detection-specific strategies.
        
        CRITICAL INSIGHT:
        =================
        In fraud detection, MISSING DATA IS A FEATURE, NOT JUST A PROBLEM!
        
        WHY?
        - Fraudsters often provide incomplete information
        - Certain fields missing together = suspicious pattern
        - Legitimate users typically have complete profiles
        
        STRATEGIES:
        -----------
        
        1. **Create Missing Indicators (ALWAYS DO THIS)**
           - Binary flag: is_field_missing
           - Count: total_missing_fields
           
           BUSINESS JUSTIFICATION:
           - 3+ missing fields = 2x fraud probability (typical finding)
           - Missing phone + missing address = red flag
           
        2. **Numerical: Median Imputation (Safe Default)**
           - Why median, not mean?
           - Mean is pulled by fraud outliers
           - Median represents "typical" transaction
           
        3. **Categorical: Mode or "Unknown" Category**
           - Mode: Most common value (safe assumption)
           - "Unknown": Explicit category for missing
           
           BUSINESS JUSTIFICATION:
           - "Unknown" category can itself be a fraud signal
           - Better than forcing an incorrect category
        """
        df = df.copy()
        
        # STEP 1: Create missing indicators (CRITICAL FOR FRAUD DETECTION)
        df = self._create_missing_indicators(df)
        
        # STEP 2: Handle numerical missing values
        if numerical_cols:
            df = self._impute_numerical(df, numerical_cols, strategy)
        
        # STEP 3: Handle categorical missing values
        if categorical_cols:
            df = self._impute_categorical(df, categorical_cols, strategy)
        
        return df
    
    def _create_missing_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create missing value indicators - essential fraud signals.
        
        BUSINESS JUSTIFICATION:
        - Missing data patterns reveal fraudster behavior
        - Incomplete applications are higher risk
        - Certain field combinations missing = known fraud pattern
        """
        # Individual missing flags
        for col in df.columns:
            if df[col].isnull().any():
                df[f'{col}_is_missing'] = df[col].isnull().astype(int)
        
        # Total missing count (aggregated risk signal)
        missing_cols = [c for c in df.columns if c.endswith('_is_missing')]
        if missing_cols:
            df['total_missing_fields'] = df[missing_cols].sum(axis=1)
        
        return df
    
    def _impute_numerical(
        self, 
        df: pd.DataFrame, 
        cols: List[str],
        strategy: str
    ) -> pd.DataFrame:
        """Impute numerical missing values."""
        
        if strategy == 'fraud_aware':
            # Use median - robust to fraud outliers
            imputer = SimpleImputer(strategy='median')
        elif strategy == 'knn':
            # KNN imputation - uses similar transactions
            # Good for preserving transaction patterns
            imputer = KNNImputer(n_neighbors=5)
        else:
            imputer = SimpleImputer(strategy='median')
        
        existing_cols = [c for c in cols if c in df.columns]
        if existing_cols:
            df[existing_cols] = imputer.fit_transform(df[existing_cols])
            self.imputers['numerical'] = imputer
        
        return df
    
    def _impute_categorical(
        self,
        df: pd.DataFrame,
        cols: List[str],
        strategy: str
    ) -> pd.DataFrame:
        """Impute categorical missing values."""
        
        for col in cols:
            if col not in df.columns:
                continue
                
            if strategy == 'fraud_aware':
                # Create explicit "Unknown" category - this IS a signal
                df[col] = df[col].fillna('UNKNOWN')
            else:
                # Mode imputation
                mode = df[col].mode()
                if len(mode) > 0:
                    df[col] = df[col].fillna(mode[0])
                else:
                    df[col] = df[col].fillna('UNKNOWN')
        
        return df
    
    # =========================================================================
    # SECTION 4: DERIVED FEATURES FOR ANOMALY DETECTION
    # =========================================================================
    
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction and derived features that indicate abnormal behavior.
        
        BUSINESS JUSTIFICATION:
        =======================
        Raw features often miss complex fraud patterns.
        Derived features capture behavioral anomalies.
        
        FEATURE CATEGORIES:
        1. Velocity Features (transaction speed)
        2. Deviation Features (how different from normal)
        3. Ratio Features (relative comparisons)
        4. Time-based Features (temporal patterns)
        5. Interaction Features (feature combinations)
        """
        df = df.copy()
        
        # =================================================================
        # 4.1 VELOCITY FEATURES
        # =================================================================
        # "How fast is this happening?"
        
        if 'Time' in df.columns:
            # Time since start of observation (in hours)
            df['time_hours'] = df['Time'] / 3600
            
            # Time of day (cyclic - fraudsters often work at night)
            df['hour_of_day'] = (df['Time'] % 86400) / 3600
            
            # Is it during sleeping hours? (midnight to 6am)
            # BUSINESS: Fraud often occurs when users are asleep
            df['is_night_transaction'] = (
                (df['hour_of_day'] >= 0) & (df['hour_of_day'] < 6)
            ).astype(int)
            
            # Weekend transactions (if day can be derived)
            df['day_of_week'] = (df['Time'] // 86400) % 7
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # =================================================================
        # 4.2 DEVIATION FEATURES (Z-Scores)
        # =================================================================
        # "How far from normal is this transaction?"
        
        if 'Amount' in df.columns:
            # Amount deviation from median
            median_amount = df['Amount'].median()
            mad_amount = (df['Amount'] - median_amount).abs().median()  # Median Absolute Deviation
            
            if mad_amount > 0:
                # Robust Z-score (uses median/MAD instead of mean/std)
                df['amount_zscore'] = (df['Amount'] - median_amount) / (1.4826 * mad_amount)
            else:
                df['amount_zscore'] = 0
            
            # BUSINESS: Transactions >3 MAD from median are very unusual
            df['is_amount_outlier'] = (df['amount_zscore'].abs() > 3).astype(int)
            
            # Amount buckets (logarithmic scale)
            df['amount_log'] = np.log1p(df['Amount'])
            
            # Transaction size category
            df['amount_category'] = pd.cut(
                df['Amount'],
                bins=[0, 10, 50, 200, 1000, float('inf')],
                labels=['tiny', 'small', 'medium', 'large', 'huge']
            ).astype(str)
        
        # =================================================================
        # 4.3 RATIO AND INTERACTION FEATURES
        # =================================================================
        # "What's the relationship between features?"
        
        # If we have PCA features (V1-V28), create important interactions
        v_cols = [c for c in df.columns if c.startswith('V') and c[1:].isdigit()]
        
        if len(v_cols) >= 2:
            # V1 * V2 interaction (often significant in fraud detection)
            if 'V1' in df.columns and 'V2' in df.columns:
                df['V1_V2_interaction'] = df['V1'] * df['V2']
            
            # Sum of absolute V-values (total "unusualness")
            df['total_v_magnitude'] = df[v_cols].abs().sum(axis=1)
            
            # Number of V-features that are outliers (|value| > 3)
            df['num_outlier_v_features'] = (df[v_cols].abs() > 3).sum(axis=1)
        
        # =================================================================
        # 4.4 AMOUNT-TIME INTERACTIONS
        # =================================================================
        # "Large transaction at unusual time?"
        
        if 'Amount' in df.columns and 'is_night_transaction' in df.columns:
            # Large night transactions are suspicious
            df['night_large_transaction'] = (
                (df['is_night_transaction'] == 1) & 
                (df['Amount'] > df['Amount'].quantile(0.9))
            ).astype(int)
        
        # =================================================================
        # 4.5 AGGREGATED RISK SCORE FEATURES
        # =================================================================
        # Combine multiple signals into composite risk indicators
        
        risk_indicators = []
        
        if 'is_amount_outlier' in df.columns:
            risk_indicators.append('is_amount_outlier')
        if 'is_night_transaction' in df.columns:
            risk_indicators.append('is_night_transaction')
        if 'total_missing_fields' in df.columns:
            df['has_missing_data'] = (df['total_missing_fields'] > 0).astype(int)
            risk_indicators.append('has_missing_data')
        if 'num_outlier_v_features' in df.columns:
            df['has_outlier_patterns'] = (df['num_outlier_v_features'] > 2).astype(int)
            risk_indicators.append('has_outlier_patterns')
        
        if risk_indicators:
            # Count of active risk indicators
            df['risk_indicator_count'] = df[risk_indicators].sum(axis=1)
        
        return df
    
    # =========================================================================
    # SECTION 5: FULL PIPELINE EXECUTION
    # =========================================================================
    
    def fit_transform(
        self,
        df: pd.DataFrame,
        numerical_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
        target_col: str = 'Class'
    ) -> pd.DataFrame:
        """
        Execute the complete feature engineering pipeline.
        
        Pipeline Order (IMPORTANT):
        1. Handle missing values FIRST (create indicators before imputation)
        2. Create derived features SECOND (before scaling)
        3. Encode categorical features THIRD
        4. Scale numerical features LAST (so derived features are also scaled)
        """
        df = df.copy()
        
        # Auto-detect column types if not provided
        if numerical_cols is None:
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if target_col in numerical_cols:
                numerical_cols.remove(target_col)
        
        if categorical_cols is None:
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        print(f"📊 Starting Feature Engineering Pipeline")
        print(f"   Numerical columns: {len(numerical_cols)}")
        print(f"   Categorical columns: {len(categorical_cols)}")
        print(f"   Total rows: {len(df)}")
        
        # Step 1: Handle missing values
        print("\n1️⃣ Handling missing values...")
        df = self.handle_missing_values(df, numerical_cols, categorical_cols)
        
        # Step 2: Create derived features
        print("2️⃣ Creating derived features...")
        df = self.create_derived_features(df)
        
        # Step 3: Encode categorical features
        print("3️⃣ Encoding categorical features...")
        # Re-detect categorical after derived features
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if categorical_cols:
            df = self.encode_categorical_features(df, categorical_cols)
        
        # Step 4: Scale numerical features
        print("4️⃣ Scaling numerical features...")
        # Re-detect numerical after all transformations
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numerical_cols:
            numerical_cols.remove(target_col)
        # Exclude binary flags from scaling
        numerical_cols = [c for c in numerical_cols if not c.endswith('_is_missing') 
                         and not c.startswith('is_') and not c.endswith('_flag')]
        
        df = self.scale_numerical_features(df, numerical_cols, method='robust')
        
        self.fitted = True
        print(f"\n✅ Pipeline complete! Final feature count: {len(df.columns)}")
        
        return df
    
    def get_feature_importance_report(self) -> str:
        """Generate a human-readable report of feature engineering decisions."""
        
        report = """
╔══════════════════════════════════════════════════════════════════════════════╗
║           FEATURE ENGINEERING PIPELINE - BUSINESS JUSTIFICATION               ║
╠══════════════════════════════════════════════════════════════════════════════╣

1. NUMERICAL SCALING (RobustScaler)
   ─────────────────────────────────
   • Uses MEDIAN and IQR instead of mean/std
   • Why? Fraud transactions are OUTLIERS - we don't want to normalize them away
   • Risk Impact: Preserves fraud signals that would be lost with StandardScaler
   
2. CATEGORICAL ENCODING
   ─────────────────────
   • Low cardinality (< 10): One-Hot Encoding
     → Each category can have unique fraud pattern
   • High cardinality (10+): Frequency Encoding  
     → Rare values are suspicious (new cards, new accounts)
   • Creates "is_rare" flag for categories appearing < 1%
   
3. MISSING VALUE HANDLING
   ───────────────────────
   • CRITICAL: Missing data IS A FEATURE in fraud detection
   • Creates binary flags for each missing field
   • Creates "total_missing_fields" count
   • Why? Fraudsters often submit incomplete information
   • Risk Impact: 3+ missing fields = typically 2x fraud rate
   
4. DERIVED FEATURES
   ─────────────────
   • Time Features: is_night_transaction, is_weekend
     → Fraud peaks during sleeping hours (2-5 AM)
   
   • Amount Features: amount_zscore, is_amount_outlier
     → Unusual amounts are primary fraud signal
   
   • Interaction Features: V1*V2, total_v_magnitude
     → Complex patterns captured by feature combinations
   
   • Risk Composite: risk_indicator_count
     → Aggregates multiple signals for quick triage

5. PIPELINE ORDER (Intentional)
   ─────────────────────────────
   Missing handling → Derived features → Encoding → Scaling
   
   Why this order?
   • Missing indicators must exist before imputation
   • Derived features use raw values (before scaling)
   • Encoding before scaling (one-hot creates new numericals)
   • Scaling last to normalize all features uniformly

╚══════════════════════════════════════════════════════════════════════════════╝
"""
        return report


# =============================================================================
# DEMONSTRATION
# =============================================================================

if __name__ == "__main__":
    # Create sample data
    np.random.seed(42)
    n = 1000
    
    sample_data = pd.DataFrame({
        'Time': np.random.randint(0, 172800, n),
        'Amount': np.random.exponential(100, n),
        'V1': np.random.normal(0, 1, n),
        'V2': np.random.normal(0, 1, n),
        'V3': np.random.normal(0, 1, n),
        'merchant_category': np.random.choice(['retail', 'online', 'atm', 'pos'], n),
        'card_type': np.random.choice(['credit', 'debit', 'prepaid'], n),
        'Class': np.random.choice([0, 1], n, p=[0.98, 0.02])
    })
    
    # Add some missing values
    sample_data.loc[sample_data.sample(frac=0.05).index, 'Amount'] = np.nan
    sample_data.loc[sample_data.sample(frac=0.03).index, 'merchant_category'] = np.nan
    
    # Run pipeline
    pipeline = FraudFeatureEngineeringPipeline()
    transformed = pipeline.fit_transform(sample_data)
    
    # Print report
    print(pipeline.get_feature_importance_report())
    
    print("\n📋 Sample of transformed data:")
    print(transformed.head())
    print(f"\n📊 Original features: {len(sample_data.columns)}")
    print(f"📊 Engineered features: {len(transformed.columns)}")
