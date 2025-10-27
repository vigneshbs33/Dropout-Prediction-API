import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import joblib
import json
import os
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Enhanced data preprocessing pipeline for student dropout prediction"""
    
    def __init__(self, data_path: str = 'data/raw_data.csv'):
        self.data_path = data_path
        self.label_encoders = {}
        self.scaler = None
        self.feature_names = []
        self.preprocessing_stats = {}
        
    def load_data(self) -> pd.DataFrame:
        """Load CSV with comprehensive error handling"""
        try:
            df = pd.read_csv(self.data_path)
            print(f"✓ Loaded {len(df)} rows and {len(df.columns)} columns")
            print(f"✓ Columns: {', '.join(df.columns.tolist())}")
            return df
        except FileNotFoundError:
            raise FileNotFoundError(f"ERROR: {self.data_path} not found!")
        except Exception as e:
            raise Exception(f"ERROR loading CSV: {str(e)}")
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize all data with improved logic"""
        
        print("\n" + "="*80)
        print("STEP 1: DATA CLEANING")
        print("="*80)
        
        original_rows = len(df)
        stats = {'original_rows': original_rows}
        
        # Make a copy to avoid SettingWithCopyWarning
        df = df.copy()
        
        # 1. STANDARDIZE TEXT COLUMNS
        text_columns = ['gender', 'department', 'scholarship', 'parental_education', 
                       'extra_curricular', 'dropout', 'sports_participation']
        
        for col in text_columns:
            if col in df.columns:
                # Convert to string, strip whitespace, uppercase
                df[col] = df[col].astype(str).str.strip().str.upper()
                # Replace all NaN-like values with actual NaN
                nan_values = ['NAN', 'NA', 'N/A', 'NONE', '', 'NULL', 'MISSING']
                df[col] = df[col].replace(nan_values, np.nan)
        
        # 2. HANDLE TARGET VARIABLE (DROPOUT) - CRITICAL!
        print("\n→ Processing target variable 'dropout'...")
        if 'dropout' not in df.columns:
            raise ValueError("ERROR: 'dropout' column not found in data!")
        
        dropout_mapping = {
            'YES': 1, 'Y': 1, '1': 1, '1.0': 1, 'TRUE': 1,
            'NO': 0, 'N': 0, '0': 0, '0.0': 0, 'FALSE': 0, 'NOPE': 0
        }
        df['dropout'] = df['dropout'].map(dropout_mapping)
        
        # Drop rows with missing target
        before_drop = len(df)
        df = df.dropna(subset=['dropout'])
        dropped_target = before_drop - len(df)
        stats['dropped_missing_target'] = dropped_target
        
        if dropped_target > 0:
            print(f"  ⚠ Dropped {dropped_target} rows with missing target variable")
        
        # Ensure dropout is integer
        df['dropout'] = df['dropout'].astype(int)
        print(f"  ✓ Target variable: {df['dropout'].sum()} dropouts, {len(df) - df['dropout'].sum()} retained")
        print(f"  ✓ Dropout rate: {df['dropout'].mean()*100:.2f}%")
        
        # 3. CLEAN BINARY COLUMNS
        print("\n→ Processing binary columns...")
        binary_mapping = {
            'YES': 1, 'Y': 1, '1': 1, '1.0': 1, 'TRUE': 1,
            'NO': 0, 'N': 0, '0': 0, '0.0': 0, 'FALSE': 0, 'NOPE': 0
        }
        
        binary_cols = ['scholarship', 'extra_curricular', 'sports_participation']
        for col in binary_cols:
            if col in df.columns:
                missing_before = df[col].isna().sum()
                df[col] = df[col].map(binary_mapping)
                # Fill remaining NaN with 0 (conservative assumption: No)
                df[col] = df[col].fillna(0).astype(int)
                print(f"  ✓ {col}: {missing_before} missing values imputed as 0")
        
        # 4. CLEAN GENDER
        print("\n→ Processing gender...")
        if 'gender' in df.columns:
            gender_mapping = {
                'M': 'MALE', 'MALE': 'MALE',
                'F': 'FEMALE', 'FEMALE': 'FEMALE',
                'O': 'OTHER', 'OTHER': 'OTHER'
            }
            missing_before = df['gender'].isna().sum()
            df['gender'] = df['gender'].map(gender_mapping)
            df['gender'] = df['gender'].fillna('UNKNOWN')
            print(f"  ✓ Gender: {missing_before} missing values → 'UNKNOWN'")
            print(f"    Distribution: {df['gender'].value_counts().to_dict()}")
        
        # 5. CLEAN DEPARTMENT
        print("\n→ Processing department...")
        if 'department' in df.columns:
            dept_mapping = {
                'CIVIL': 'CIVIL', 'ECE': 'ECE', 'ME': 'ME', 
                'COMMERCE': 'COMMERCE', 'BIO': 'BIO', 'ARTS': 'ARTS',
                'CS': 'CS', 'IT': 'IT', 'EEE': 'EEE'
            }
            missing_before = df['department'].isna().sum()
            df['department'] = df['department'].map(dept_mapping)
            df['department'] = df['department'].fillna('UNKNOWN')
            print(f"  ✓ Department: {missing_before} missing values → 'UNKNOWN'")
            print(f"    Distribution: {df['department'].value_counts().to_dict()}")
        
        # 6. CLEAN PARENTAL EDUCATION
        print("\n→ Processing parental education...")
        if 'parental_education' in df.columns:
            edu_mapping = {
                'PRIMARY': 'PRIMARY',
                'SECONDARY': 'SECONDARY', 'HIGH SCHOOL': 'SECONDARY',
                'GRADUATE': 'GRADUATE', 'COLLEGE': 'GRADUATE',
                'POSTGRADUATE': 'POSTGRADUATE', 'POST GRADUATE': 'POSTGRADUATE'
            }
            missing_before = df['parental_education'].isna().sum()
            df['parental_education'] = df['parental_education'].map(edu_mapping)
            df['parental_education'] = df['parental_education'].fillna('UNKNOWN')
            print(f"  ✓ Parental education: {missing_before} missing values → 'UNKNOWN'")
            print(f"    Distribution: {df['parental_education'].value_counts().to_dict()}")
        
        # 7. CLEAN NUMERIC COLUMNS WITH SMART IMPUTATION
        print("\n→ Processing numeric columns...")
        numeric_config = {
            'age': {'min': 15, 'max': 35, 'strategy': 'median'},
            'cgpa': {'min': 0, 'max': 10, 'strategy': 'median'},
            'attendance_rate': {'min': 0, 'max': 100, 'strategy': 'median'},
            'family_income': {'min': 0, 'max': 1000000, 'strategy': 'median'},
            'past_failures': {'min': 0, 'max': 10, 'strategy': 'constant', 'fill_value': 0},
            'study_hours_per_week': {'min': 0, 'max': 168, 'strategy': 'median'},
            'assignments_submitted': {'min': 0, 'max': 100, 'strategy': 'median'},
            'projects_completed': {'min': 0, 'max': 20, 'strategy': 'median'},
            'total_activities': {'min': 0, 'max': 50, 'strategy': 'median'}
        }
        
        for col, config in numeric_config.items():
            if col in df.columns:
                # Convert to numeric
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
                missing_count = df[col].isna().sum()
                
                # Impute based on strategy
                if config['strategy'] == 'median':
                    fill_val = df[col].median()
                    if pd.isna(fill_val):  # All values are NaN
                        fill_val = (config['min'] + config['max']) / 2
                elif config['strategy'] == 'constant':
                    fill_val = config.get('fill_value', 0)
                
                df[col] = df[col].fillna(fill_val)
                
                # Clip to valid range
                df[col] = df[col].clip(config['min'], config['max'])
                
                print(f"  ✓ {col}: {missing_count} missing → {fill_val:.2f}, "
                      f"range [{df[col].min():.1f}, {df[col].max():.1f}]")
        
        # 8. REMOVE DUPLICATE ROWS
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            df = df.drop_duplicates()
            print(f"\n⚠ Removed {duplicates} duplicate rows")
            stats['duplicates_removed'] = duplicates
        
        stats['final_rows'] = len(df)
        stats['total_dropped'] = original_rows - len(df)
        
        self.preprocessing_stats['cleaning'] = stats
        
        print(f"\n✓ Data cleaning complete: {len(df)} rows retained ({stats['total_dropped']} dropped)")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features with better logic"""
        
        print("\n" + "="*80)
        print("STEP 2: FEATURE ENGINEERING")
        print("="*80)
        
        df = df.copy()
        
        # Risk indicators - binary flags
        print("\n→ Creating risk indicator features...")
        df['low_attendance'] = (df['attendance_rate'] < 75).astype(int)
        df['low_cgpa'] = (df['cgpa'] < 5.0).astype(int)
        df['high_failures'] = (df['past_failures'] > 2).astype(int)
        df['low_study_hours'] = (df['study_hours_per_week'] < 10).astype(int)
        df['financial_pressure'] = (df['family_income'] < 50000).astype(int)
        df['low_assignment_rate'] = (df['assignments_submitted'] < 80).astype(int)
        
        # Performance indicators
        df['excellent_attendance'] = (df['attendance_rate'] >= 90).astype(int)
        df['high_cgpa'] = (df['cgpa'] >= 7.0).astype(int)
        df['highly_engaged'] = (df['total_activities'] > 7).astype(int)
        
        print(f"  ✓ Created 9 risk/performance indicators")
        
        # Composite scores
        print("\n→ Creating composite scores...")
        
        # Engagement score (0-100 scale)
        df['engagement_score'] = (
            df['assignments_submitted'] * 0.3 +
            (df['projects_completed'] / 20 * 100) * 0.25 +
            (df['total_activities'] / 50 * 100) * 0.25 +
            df['attendance_rate'] * 0.2
        ).clip(0, 100)
        
        # Academic struggle score (higher = more struggle)
        df['academic_struggle_score'] = (
            df['past_failures'] * 15 +
            (10 - df['cgpa']) * 10 +
            (100 - df['attendance_rate']) * 0.5 +
            (100 - df['assignments_submitted']) * 0.3
        )
        
        # Study effectiveness (assignments per study hour)
        df['study_effectiveness'] = df['assignments_submitted'] / (df['study_hours_per_week'] + 1)
        
        # Academic momentum (CGPA * attendance interaction)
        df['academic_momentum'] = (df['attendance_rate'] / 100) * df['cgpa']
        
        # Workload balance
        df['workload_balance'] = df['study_hours_per_week'] / (df['total_activities'] + 1)
        
        print(f"  ✓ Created 5 composite scores")
        
        # Interaction features
        print("\n→ Creating interaction features...")
        df['cgpa_attendance_interaction'] = df['cgpa'] * (df['attendance_rate'] / 100)
        df['income_failures_interaction'] = df['family_income'] * (1 / (df['past_failures'] + 1))
        
        print(f"  ✓ Created 2 interaction features")
        
        # Statistical features
        print("\n→ Creating statistical features...")
        df['age_zscore'] = (df['age'] - df['age'].mean()) / (df['age'].std() + 1e-8)
        df['cgpa_zscore'] = (df['cgpa'] - df['cgpa'].mean()) / (df['cgpa'].std() + 1e-8)
        
        print(f"  ✓ Created 2 statistical features")
        
        total_new_features = 18
        print(f"\n✓ Feature engineering complete: {total_new_features} new features created")
        
        return df
    
    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables with proper handling"""
        
        print("\n" + "="*80)
        print("STEP 3: CATEGORICAL ENCODING")
        print("="*80)
        
        df = df.copy()
        categorical_cols = ['gender', 'department', 'parental_education']
        
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                
                # Create mapping dictionary for interpretability
                mapping = dict(zip(le.classes_, le.transform(le.classes_)))
                print(f"\n→ Encoded '{col}': {len(le.classes_)} unique values")
                print(f"  Mapping: {mapping}")
        
        # Save encoders
        os.makedirs('models', exist_ok=True)
        joblib.dump(self.label_encoders, 'models/label_encoders.pkl')
        print(f"\n✓ Saved label encoders to models/label_encoders.pkl")
        
        return df
    
    def normalize_features(self, df: pd.DataFrame, target_col: str = 'dropout') -> Tuple:
        """Normalize features using StandardScaler"""
        
        print("\n" + "="*80)
        print("STEP 4: FEATURE NORMALIZATION")
        print("="*80)
        
        # Separate features and target
        cols_to_drop = [target_col]
        if 'student_id' in df.columns:
            cols_to_drop.append('student_id')
        
        X = df.drop(cols_to_drop, axis=1, errors='ignore')
        y = df[target_col]
        
        print(f"\n→ Normalizing {len(X.columns)} features...")
        
        # Fit and transform
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        # Save scaler and feature names
        joblib.dump(self.scaler, 'models/scaler.pkl')
        self.feature_names = list(X.columns)
        
        with open('models/feature_names.json', 'w') as f:
            json.dump(self.feature_names, f, indent=2)
        
        print(f"✓ Saved scaler and {len(self.feature_names)} feature names")
        
        return X_scaled, y
    
    def run_pipeline(self) -> Tuple:
        """Execute complete preprocessing pipeline"""
        
        print("\n" + "="*80)
        print("STUDENT DROPOUT PREDICTION - DATA PREPROCESSING PIPELINE")
        print("="*80 + "\n")
        
        # Step 1: Load
        df = self.load_data()
        
        # Step 2: Clean
        df = self.clean_data(df)
        
        # Step 3: Engineer features
        df = self.engineer_features(df)
        
        # Save intermediate cleaned data
        os.makedirs('data', exist_ok=True)
        df.to_csv('data/cleaned_data_readable.csv', index=False)
        print(f"\n✓ Saved human-readable cleaned data to data/cleaned_data_readable.csv")
        
        # Step 4: Encode categorical
        df = self.encode_categorical(df)
        
        # Save encoded data
        df.to_csv('data/cleaned_data_encoded.csv', index=False)
        print(f"✓ Saved encoded data to data/cleaned_data_encoded.csv")
        
        # Step 5: Normalize
        X, y = self.normalize_features(df)
        
        # Save final processed data
        final_df = X.copy()
        final_df['dropout'] = y
        final_df.to_csv('data/processed_data.csv', index=False)
        print(f"✓ Saved final processed data to data/processed_data.csv")
        
        # Print summary
        self._print_summary(X, y)
        
        return X, y, self.feature_names
    
    def _print_summary(self, X: pd.DataFrame, y: pd.Series):
        """Print preprocessing summary"""
        
        print("\n" + "="*80)
        print("PREPROCESSING COMPLETE - SUMMARY")
        print("="*80)
        print(f"Total samples:        {len(X):,}")
        print(f"Total features:       {len(self.feature_names)}")
        print(f"Dropout cases:        {y.sum():,} ({y.mean()*100:.2f}%)")
        print(f"Retained cases:       {len(y) - y.sum():,} ({(1-y.mean())*100:.2f}%)")
        print(f"\nClass balance ratio:  1:{(len(y) - y.sum()) / max(y.sum(), 1):.2f}")
        print(f"\nFiles saved:")
        print(f"  • data/cleaned_data_readable.csv")
        print(f"  • data/cleaned_data_encoded.csv")
        print(f"  • data/processed_data.csv")
        print(f"  • models/label_encoders.pkl")
        print(f"  • models/scaler.pkl")
        print(f"  • models/feature_names.json")
        print("="*80)


def main():
    """Main execution"""
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(data_path='data/raw_data.csv')
    
    # Run pipeline
    X, y, feature_names = preprocessor.run_pipeline()
    
    return X, y, feature_names


if __name__ == "__main__":
    main()