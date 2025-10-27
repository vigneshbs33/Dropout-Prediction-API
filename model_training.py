import pandas as pd
import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    AdaBoostClassifier,
    VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import (
    train_test_split, 
    cross_val_score, 
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import json
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


class ModelTrainer:
    """Enhanced model training pipeline with multiple algorithms and tuning"""
    
    def __init__(self, data_path='data/processed_data.csv', test_size=0.2, random_state=42):
        self.data_path = data_path
        self.test_size = test_size
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = []
        self.metrics_history = {}
        
    def load_data(self):
        """Load preprocessed data"""
        print("="*80)
        print("LOADING DATA")
        print("="*80)
        
        df = pd.read_csv(self.data_path)
        
        # Separate features and target
        y = df['dropout']
        X = df.drop('dropout', axis=1)
        
        self.feature_names = list(X.columns)
        
        print(f"✓ Loaded {len(X)} samples with {len(self.feature_names)} features")
        print(f"✓ Class distribution: {dict(y.value_counts())}")
        print(f"✓ Dropout rate: {y.mean()*100:.2f}%")
        
        return X, y
    
    def handle_class_imbalance(self, X_train, y_train, method='smote'):
        """Handle imbalanced dataset using various techniques"""
        print("\n" + "="*80)
        print("HANDLING CLASS IMBALANCE")
        print("="*80)
        
        print(f"\nOriginal class distribution:")
        print(f"  Class 0 (No dropout): {(y_train == 0).sum()}")
        print(f"  Class 1 (Dropout): {(y_train == 1).sum()}")
        print(f"  Ratio: 1:{(y_train == 0).sum() / max((y_train == 1).sum(), 1):.2f}")
        
        if method == 'smote':
            print(f"\n→ Applying SMOTE (Synthetic Minority Over-sampling)...")
            smote = SMOTE(random_state=self.random_state)
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        elif method == 'undersample':
            print(f"\n→ Applying Random Under-sampling...")
            rus = RandomUnderSampler(random_state=self.random_state)
            X_resampled, y_resampled = rus.fit_resample(X_train, y_train)
        elif method == 'combined':
            print(f"\n→ Applying Combined SMOTE + Under-sampling...")
            smote = SMOTE(sampling_strategy=0.8, random_state=self.random_state)
            rus = RandomUnderSampler(sampling_strategy=0.9, random_state=self.random_state)
            X_temp, y_temp = smote.fit_resample(X_train, y_train)
            X_resampled, y_resampled = rus.fit_resample(X_temp, y_temp)
        else:
            print(f"\n→ No resampling applied, using class weights")
            return X_train, y_train
        
        print(f"\nResampled class distribution:")
        print(f"  Class 0 (No dropout): {(y_resampled == 0).sum()}")
        print(f"  Class 1 (Dropout): {(y_resampled == 1).sum()}")
        print(f"  Ratio: 1:{(y_resampled == 0).sum() / max((y_resampled == 1).sum(), 1):.2f}")
        
        return X_resampled, y_resampled
    
    def train_multiple_models(self, X_train, y_train, use_tuning=True):
        """Train multiple classification models"""
        print("\n" + "="*80)
        print("TRAINING MULTIPLE MODELS")
        print("="*80)
        
        # Define models with their hyperparameter grids
        model_configs = {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=self.random_state, n_jobs=-1),
                'params': {
                    'n_estimators': [100, 150, 200],
                    'max_depth': [10, 12, 15, None],
                    'min_samples_split': [5, 10, 15],
                    'min_samples_leaf': [2, 4, 6],
                    'max_features': ['sqrt', 'log2'],
                    'class_weight': ['balanced', 'balanced_subsample']
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [100, 150, 200],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'max_depth': [3, 5, 7],
                    'min_samples_split': [5, 10],
                    'min_samples_leaf': [2, 4],
                    'subsample': [0.8, 0.9, 1.0]
                }
            },
            'LogisticRegression': {
                'model': LogisticRegression(random_state=self.random_state, max_iter=1000),
                'params': {
                    'C': [0.01, 0.1, 1, 10, 100],
                    'penalty': ['l2'],
                    'solver': ['lbfgs', 'saga'],
                    'class_weight': ['balanced', None]
                }
            },
            'SVM': {
                'model': SVC(probability=True, random_state=self.random_state),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear'],
                    'gamma': ['scale', 'auto'],
                    'class_weight': ['balanced', None]
                }
            }
        }
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        
        for name, config in model_configs.items():
            print(f"\n→ Training {name}...")
            
            if use_tuning:
                # Use RandomizedSearchCV for faster tuning
                print(f"  Performing hyperparameter tuning...")
                n_iter = 20 if name != 'LogisticRegression' else 10
                
                search = RandomizedSearchCV(
                    config['model'],
                    config['params'],
                    n_iter=n_iter,
                    cv=cv,
                    scoring='roc_auc',
                    n_jobs=-1,
                    random_state=self.random_state,
                    verbose=0
                )
                search.fit(X_train, y_train)
                
                self.models[name] = search.best_estimator_
                print(f"  ✓ Best params: {search.best_params_}")
                print(f"  ✓ Best CV ROC-AUC: {search.best_score_:.4f}")
            else:
                # Use default or pre-optimized parameters
                if name == 'RandomForest':
                    model = RandomForestClassifier(
                        n_estimators=150, max_depth=12, min_samples_split=10,
                        min_samples_leaf=5, class_weight='balanced',
                        random_state=self.random_state, n_jobs=-1
                    )
                elif name == 'GradientBoosting':
                    model = GradientBoostingClassifier(
                        n_estimators=150, learning_rate=0.05, max_depth=5,
                        random_state=self.random_state
                    )
                elif name == 'LogisticRegression':
                    model = LogisticRegression(
                        C=1.0, class_weight='balanced',
                        random_state=self.random_state, max_iter=1000
                    )
                else:  # SVM
                    model = SVC(
                        C=1.0, kernel='rbf', probability=True,
                        class_weight='balanced', random_state=self.random_state
                    )
                
                model.fit(X_train, y_train)
                self.models[name] = model
                print(f"  ✓ Trained with default parameters")
        
        print(f"\n✓ Trained {len(self.models)} models successfully")
    
    def create_ensemble_model(self, X_train, y_train):
        """Create voting ensemble from trained models"""
        print("\n" + "="*80)
        print("CREATING ENSEMBLE MODEL")
        print("="*80)
        
        # Create soft voting classifier
        estimators = [(name, model) for name, model in self.models.items()]
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=-1
        )
        
        print(f"→ Training ensemble with {len(estimators)} models...")
        ensemble.fit(X_train, y_train)
        
        self.models['Ensemble'] = ensemble
        print(f"✓ Ensemble model created and trained")
    
    def evaluate_models(self, X_train, X_test, y_train, y_test):
        """Comprehensive evaluation of all models"""
        print("\n" + "="*80)
        print("MODEL EVALUATION")
        print("="*80)
        
        results = {}
        best_score = 0
        
        for name, model in self.models.items():
            print(f"\n→ Evaluating {name}...")
            
            # Predictions
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            y_test_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            metrics = {
                'train_accuracy': accuracy_score(y_train, y_train_pred),
                'test_accuracy': accuracy_score(y_test, y_test_pred),
                'precision': precision_score(y_test, y_test_pred),
                'recall': recall_score(y_test, y_test_pred),
                'f1_score': f1_score(y_test, y_test_pred),
                'roc_auc': roc_auc_score(y_test, y_test_proba),
                'avg_precision': average_precision_score(y_test, y_test_proba),
            }
            
            # Cross-validation
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
            metrics['cv_roc_auc_mean'] = cv_scores.mean()
            metrics['cv_roc_auc_std'] = cv_scores.std()
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_test_pred)
            tn, fp, fn, tp = cm.ravel()
            
            metrics['confusion_matrix'] = {
                'true_negatives': int(tn),
                'false_positives': int(fp),
                'false_negatives': int(fn),
                'true_positives': int(tp)
            }
            
            # Specificity and sensitivity
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            results[name] = metrics
            
            # Print summary
            print(f"  Test Accuracy:  {metrics['test_accuracy']:.4f}")
            print(f"  Precision:      {metrics['precision']:.4f}")
            print(f"  Recall:         {metrics['recall']:.4f}")
            print(f"  F1-Score:       {metrics['f1_score']:.4f}")
            print(f"  ROC-AUC:        {metrics['roc_auc']:.4f}")
            print(f"  CV ROC-AUC:     {metrics['cv_roc_auc_mean']:.4f} (±{metrics['cv_roc_auc_std']:.4f})")
            
            # Track best model based on ROC-AUC
            if metrics['roc_auc'] > best_score:
                best_score = metrics['roc_auc']
                self.best_model = model
                self.best_model_name = name
        
        print(f"\n{'='*80}")
        print(f"BEST MODEL: {self.best_model_name} (ROC-AUC: {best_score:.4f})")
        print(f"{'='*80}")
        
        self.metrics_history = results
        return results
    
    def print_detailed_report(self, X_test, y_test):
        """Print detailed classification report for best model"""
        print("\n" + "="*80)
        print(f"DETAILED REPORT - {self.best_model_name}")
        print("="*80)
        
        y_pred = self.best_model.predict(X_test)
        
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred, 
            target_names=['No Dropout (0)', 'Dropout (1)'],
            digits=4
        ))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"                  Predicted")
        print(f"                  No    Yes")
        print(f"Actual No      {cm[0,0]:5d} {cm[0,1]:5d}")
        print(f"Actual Yes     {cm[1,0]:5d} {cm[1,1]:5d}")
        
        # Calculate additional metrics
        tn, fp, fn, tp = cm.ravel()
        print(f"\nDetailed Metrics:")
        print(f"  True Negatives:  {tn:5d} (Correctly identified non-dropouts)")
        print(f"  False Positives: {fp:5d} (False alarms)")
        print(f"  False Negatives: {fn:5d} (Missed dropouts)")
        print(f"  True Positives:  {tp:5d} (Correctly identified dropouts)")
        print(f"\n  Specificity (TNR): {tn/(tn+fp):.4f} (How well we identify non-dropouts)")
        print(f"  Sensitivity (TPR): {tp/(tp+fn):.4f} (How well we catch actual dropouts)")
    
    def calculate_feature_importance(self, X_test, y_test):
        """Calculate feature importance for best model"""
        print("\n" + "="*80)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*80)
        
        importance_data = {}
        
        # Random Forest / Tree-based importance
        if hasattr(self.best_model, 'feature_importances_'):
            print("\n→ Calculating tree-based feature importance...")
            
            rf_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.best_model.feature_importances_,
            }).sort_values('importance', ascending=False)
            
            print("\nTop 15 Most Important Features:")
            print(rf_importance.head(15).to_string(index=False))
            
            importance_data['tree_based'] = rf_importance.to_dict('records')
        
        # SHAP values
        if SHAP_AVAILABLE:
            try:
                print("\n→ Calculating SHAP values (this may take a moment)...")
                
                # Use TreeExplainer for tree-based models, KernelExplainer for others
                if hasattr(self.best_model, 'feature_importances_'):
                    explainer = shap.TreeExplainer(self.best_model)
                    shap_values = explainer.shap_values(X_test)
                    
                    # Handle different SHAP value formats
                    if isinstance(shap_values, list):
                        shap_importance = np.abs(shap_values[1]).mean(axis=0)
                    else:
                        shap_importance = np.abs(shap_values).mean(axis=0)
                else:
                    # For non-tree models, sample data for efficiency
                    sample_size = min(100, len(X_test))
                    X_sample = X_test.iloc[:sample_size]
                    explainer = shap.KernelExplainer(
                        self.best_model.predict_proba,
                        X_sample
                    )
                    shap_values = explainer.shap_values(X_sample)
                    if isinstance(shap_values, list):
                        shap_importance = np.abs(shap_values[1]).mean(axis=0)
                    else:
                        shap_importance = np.abs(shap_values).mean(axis=0)
                
                shap_df = pd.DataFrame({
                    'feature': self.feature_names,
                    'shap_importance': shap_importance,
                }).sort_values('shap_importance', ascending=False)
                
                print("\nTop 15 Features by SHAP Values:")
                print(shap_df.head(15).to_string(index=False))
                
                importance_data['shap'] = shap_df.to_dict('records')
            except Exception as e:
                print(f"⚠ SHAP calculation failed: {str(e)}")
                importance_data['shap'] = []
        else:
            print("\n⚠ SHAP not available, skipping SHAP analysis")
            importance_data['shap'] = []
        
        return importance_data
    
    def save_models_and_results(self, importance_data):
        """Save all models, metrics, and analysis results"""
        print("\n" + "="*80)
        print("SAVING MODELS AND RESULTS")
        print("="*80)
        
        os.makedirs('models', exist_ok=True)
        
        # Save best model
        joblib.dump(self.best_model, 'models/best_model.pkl')
        print(f"✓ Saved best model ({self.best_model_name}) to models/best_model.pkl")
        
        # Save all models
        for name, model in self.models.items():
            filename = f"models/{name.lower().replace(' ', '_')}_model.pkl"
            joblib.dump(model, filename)
        print(f"✓ Saved all {len(self.models)} models")
        
        # Save metrics
        with open('models/all_metrics.json', 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            metrics_json = {}
            for model_name, metrics in self.metrics_history.items():
                metrics_json[model_name] = {
                    k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                    for k, v in metrics.items()
                }
            json.dump(metrics_json, f, indent=2)
        print(f"✓ Saved metrics to models/all_metrics.json")
        
        # Save feature importance
        with open('models/feature_importance.json', 'w') as f:
            json.dump(importance_data, f, indent=2)
        print(f"✓ Saved feature importance to models/feature_importance.json")
        
        # Save model metadata
        metadata = {
            'best_model': self.best_model_name,
            'best_roc_auc': float(self.metrics_history[self.best_model_name]['roc_auc']),
            'training_date': datetime.now().isoformat(),
            'feature_count': len(self.feature_names),
            'models_trained': list(self.models.keys())
        }
        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"✓ Saved metadata to models/model_metadata.json")
    
    def run_pipeline(self, balance_method='smote', use_tuning=True, create_ensemble=True):
        """Execute complete training pipeline"""
        print("\n" + "="*80)
        print("STUDENT DROPOUT PREDICTION - MODEL TRAINING PIPELINE")
        print("="*80 + "\n")
        
        # Load data
        X, y = self.load_data()
        
        # Split data
        print("\n→ Splitting data into train/test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.test_size, 
            random_state=self.random_state, 
            stratify=y
        )
        print(f"✓ Train set: {len(X_train)} samples")
        print(f"✓ Test set:  {len(X_test)} samples")
        
        # Handle class imbalance
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(
            X_train, y_train, method=balance_method
        )
        
        # Train multiple models
        self.train_multiple_models(X_train_balanced, y_train_balanced, use_tuning=use_tuning)
        
        # Create ensemble (optional)
        if create_ensemble and len(self.models) > 1:
            self.create_ensemble_model(X_train_balanced, y_train_balanced)
        
        # Evaluate all models
        results = self.evaluate_models(X_train, X_test, y_train, y_test)
        
        # Print detailed report for best model
        self.print_detailed_report(X_test, y_test)
        
        # Calculate feature importance
        importance_data = self.calculate_feature_importance(X_test, y_test)
        
        # Save everything
        self.save_models_and_results(importance_data)
        
        # Print final summary
        self._print_final_summary()
        
        return self.best_model, results
    
    def _print_final_summary(self):
        """Print final training summary"""
        print("\n" + "="*80)
        print("TRAINING COMPLETE - SUMMARY")
        print("="*80)
        
        best_metrics = self.metrics_history[self.best_model_name]
        
        print(f"\nBest Model: {self.best_model_name}")
        print(f"  • Test Accuracy:  {best_metrics['test_accuracy']:.2%}")
        print(f"  • Precision:      {best_metrics['precision']:.4f}")
        print(f"  • Recall:         {best_metrics['recall']:.4f}")
        print(f"  • F1-Score:       {best_metrics['f1_score']:.4f}")
        print(f"  • ROC-AUC:        {best_metrics['roc_auc']:.4f}")
        
        print(f"\nAll Models Trained:")
        for name in self.models.keys():
            roc = self.metrics_history[name]['roc_auc']
            marker = "★" if name == self.best_model_name else " "
            print(f"  {marker} {name:20s} ROC-AUC: {roc:.4f}")
        
        print(f"\nFiles Saved:")
        print(f"  • models/best_model.pkl")
        print(f"  • models/all_metrics.json")
        print(f"  • models/feature_importance.json")
        print(f"  • models/model_metadata.json")
        print(f"  • models/[model_name]_model.pkl (x{len(self.models)})")
        
        print("="*80)


def main():
    """Main execution function"""
    
    # Initialize trainer
    trainer = ModelTrainer(
        data_path='data/processed_data.csv',
        test_size=0.2,
        random_state=42
    )
    
    # Run complete pipeline
    best_model, results = trainer.run_pipeline(
        balance_method='smote',      # Options: 'smote', 'undersample', 'combined', 'none'
        use_tuning=True,              # Set to False for faster training
        create_ensemble=True          # Create voting ensemble
    )
    
    return best_model, results


if __name__ == "__main__":
    main()