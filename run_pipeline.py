
"""
Complete ML Pipeline Runner
Executes preprocessing, training, and starts the API server
python run_pipeline.py --no-tuning
"""

import subprocess
import sys
import os
from datetime import datetime


class PipelineRunner:
    """Orchestrates the complete ML pipeline"""
    
    def __init__(self):
        self.steps = []
        self.results = {}
        
    def log(self, message, level="INFO"):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}")
    
    def check_file_exists(self, filepath):
        """Check if required file exists"""
        if not os.path.exists(filepath):
            self.log(f"ERROR: Required file not found: {filepath}", "ERROR")
            return False
        return True
    
    def run_preprocessing(self):
        """Run data preprocessing pipeline"""
        self.log("="*80)
        self.log("STEP 1: DATA PREPROCESSING")
        self.log("="*80)
        
        if not self.check_file_exists('data/raw_data.csv'):
            self.log("Please ensure data/raw_data.csv exists", "ERROR")
            return False
        
        try:
            # Import and run preprocessing
            from preprocessing import DataPreprocessor
            
            preprocessor = DataPreprocessor(data_path='data/raw_data.csv')
            X, y, feature_names = preprocessor.run_pipeline()
            
            self.results['preprocessing'] = {
                'samples': len(X),
                'features': len(feature_names),
                'dropout_rate': float(y.mean())
            }
            
            self.log("✓ Preprocessing completed successfully")
            return True
            
        except Exception as e:
            self.log(f"Preprocessing failed: {str(e)}", "ERROR")
            return False
    
    def run_training(self, balance_method='smote', use_tuning=True):
        """Run model training pipeline"""
        self.log("="*80)
        self.log("STEP 2: MODEL TRAINING")
        self.log("="*80)
        
        if not self.check_file_exists('data/processed_data.csv'):
            self.log("Processed data not found. Run preprocessing first.", "ERROR")
            return False
        
        try:
            # Import and run training
            from model_training import ModelTrainer
            
            trainer = ModelTrainer(
                data_path='data/processed_data.csv',
                test_size=0.2,
                random_state=42
            )
            
            best_model, results = trainer.run_pipeline(
                balance_method=balance_method,
                use_tuning=use_tuning,
                create_ensemble=True
            )
            
            self.results['training'] = results
            
            self.log("✓ Training completed successfully")
            return True
            
        except Exception as e:
            self.log(f"Training failed: {str(e)}", "ERROR")
            return False
    
    def verify_models(self):
        """Verify all required models and artifacts exist"""
        self.log("="*80)
        self.log("STEP 3: VERIFICATION")
        self.log("="*80)
        
        required_files = [
            'models/best_model.pkl',
            'models/scaler.pkl',
            'models/label_encoders.pkl',
            'models/feature_names.json',
            'models/feature_importance.json',
            'models/model_metadata.json'
        ]
        
        all_exist = True
        for filepath in required_files:
            if os.path.exists(filepath):
                self.log(f"✓ Found: {filepath}")
            else:
                self.log(f"✗ Missing: {filepath}", "ERROR")
                all_exist = False
        
        return all_exist
    
    def start_api_server(self, port=5000, debug=False):
        """Start Flask API server"""
        self.log("="*80)
        self.log("STEP 4: STARTING API SERVER")
        self.log("="*80)
        
        if not self.verify_models():
            self.log("Cannot start API - required files missing", "ERROR")
            return False
        
        self.log(f"Starting Flask server on port {port}...")
        self.log(f"API will be available at: http://localhost:{port}/api/health")
        self.log("Press Ctrl+C to stop the server")
        
        try:
            os.environ['PORT'] = str(port)
            os.environ['FLASK_DEBUG'] = str(debug)
            
            # Run the Flask app
            subprocess.run([sys.executable, 'app.py'])
            
        except KeyboardInterrupt:
            self.log("Server stopped by user")
        except Exception as e:
            self.log(f"Server error: {str(e)}", "ERROR")
            return False
        
        return True
    
    def run_full_pipeline(self, skip_preprocessing=False, skip_training=False,
                         balance_method='smote', use_tuning=True, start_server=True):
        """Run the complete pipeline"""
        
        self.log("="*80)
        self.log("STUDENT DROPOUT PREDICTION - COMPLETE PIPELINE")
        self.log("="*80)
        
        # Step 1: Preprocessing
        if not skip_preprocessing:
            if not self.run_preprocessing():
                self.log("Pipeline failed at preprocessing stage", "ERROR")
                return False
        else:
            self.log("Skipping preprocessing (using existing processed data)")
        
        # Step 2: Training
        if not skip_training:
            if not self.run_training(balance_method=balance_method, use_tuning=use_tuning):
                self.log("Pipeline failed at training stage", "ERROR")
                return False
        else:
            self.log("Skipping training (using existing models)")
        
        # Step 3: Verification
        if not self.verify_models():
            self.log("Pipeline verification failed", "ERROR")
            return False
        
        # Step 4: Start server
        if start_server:
            self.start_api_server()
        else:
            self.log("Pipeline completed successfully!")
            self.log("Run with start_server=True to start the API")
        
        return True
    
    def print_summary(self):
        """Print pipeline execution summary"""
        self.log("="*80)
        self.log("PIPELINE EXECUTION SUMMARY")
        self.log("="*80)
        
        if 'preprocessing' in self.results:
            self.log("Preprocessing:")
            self.log(f"  • Samples: {self.results['preprocessing']['samples']}")
            self.log(f"  • Features: {self.results['preprocessing']['features']}")
            self.log(f"  • Dropout Rate: {self.results['preprocessing']['dropout_rate']*100:.2f}%")
        
        if 'training' in self.results:
            self.log("\nTraining Results:")
            for model_name, metrics in self.results['training'].items():
                self.log(f"  • {model_name}: ROC-AUC = {metrics.get('roc_auc', 0):.4f}")
        
        self.log("="*80)


# ============================================================================
# requirements.txt - Python dependencies
# ============================================================================

"""
# Core ML libraries
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
joblib>=1.2.0

# Imbalanced learning
imbalanced-learn>=0.10.0

# Model interpretation (optional)
shap>=0.41.0

# API
flask>=2.3.0
flask-cors>=4.0.0

# Optional: Gemini AI
google-generativeai>=0.3.0

# Development
python-dotenv>=1.0.0
"""


# ============================================================================
# Main execution
# ============================================================================

def main():
    """Main execution function"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description='Student Dropout Prediction Pipeline')
    parser.add_argument('--skip-preprocessing', action='store_true',
                       help='Skip preprocessing step')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip training step')
    parser.add_argument('--no-tuning', action='store_true',
                       help='Disable hyperparameter tuning (faster)')
    parser.add_argument('--balance-method', type=str, default='smote',
                       choices=['smote', 'undersample', 'combined', 'none'],
                       help='Class balancing method')
    parser.add_argument('--no-server', action='store_true',
                       help='Do not start API server')
    parser.add_argument('--port', type=int, default=5000,
                       help='API server port')
    
    args = parser.parse_args()
    
    # Create pipeline runner
    runner = PipelineRunner()
    
    # Run pipeline
    success = runner.run_full_pipeline(
        skip_preprocessing=args.skip_preprocessing,
        skip_training=args.skip_training,
        balance_method=args.balance_method,
        use_tuning=not args.no_tuning,
        start_server=not args.no_server
    )
    
    # Print summary
    runner.print_summary()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
