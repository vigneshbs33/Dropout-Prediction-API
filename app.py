from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
import os
import logging
from functools import wraps
from typing import Dict, List, Tuple, Any
import traceback

# Optional Gemini integration
try:
    from gemini_advisor import generate_personalized_advice
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("WARNING: Gemini advisor not available")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Global variables for models and artifacts
MODEL_CACHE = {
    'best_model': None,
    'all_models': {},
    'scaler': None,
    'label_encoders': {},
    'feature_names': [],
    'feature_importance': {},
    'model_metadata': {},
    'config': {}
}


class ModelPredictor:
    """Handles all prediction and preprocessing logic"""
    
    def __init__(self, model_cache: Dict):
        self.cache = model_cache
        
    def preprocess_single(self, data: Dict) -> np.ndarray:
        """Preprocess single student data for prediction"""
        df = pd.DataFrame([data])
        
        # 1. Standardize text columns
        text_columns = ['gender', 'department', 'parental_education']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()
        
        # 2. Handle binary columns
        binary_mapping = {
            'YES': 1, 'Y': 1, '1': 1, '1.0': 1, 'TRUE': 1,
            'NO': 0, 'N': 0, '0': 0, '0.0': 0, 'FALSE': 0
        }
        
        binary_cols = ['scholarship', 'extra_curricular', 'sports_participation']
        for col in binary_cols:
            if col in df.columns:
                val = str(df[col].iloc[0]).upper()
                df[col] = binary_mapping.get(val, 0)
        
        # 3. Ensure numeric columns
        numeric_cols = [
            'age', 'cgpa', 'attendance_rate', 'family_income', 'past_failures',
            'study_hours_per_week', 'assignments_submitted', 'projects_completed',
            'total_activities'
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        # 4. Encode categorical variables
        for col, encoder in self.cache['label_encoders'].items():
            if col in df.columns:
                try:
                    df[col] = encoder.transform(df[col])
                except Exception as e:
                    logger.warning(f"Failed to encode {col}: {e}, using default 0")
                    df[col] = 0
        
        # 5. Engineer features (must match training)
        df = self._engineer_features(df)
        
        # 6. Select features in correct order
        X = df[self.cache['feature_names']]
        
        # 7. Scale features
        X_scaled = self.cache['scaler'].transform(X)
        
        return X_scaled
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features exactly as in training pipeline"""
        
        # Risk indicators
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
        
        # Composite scores
        df['engagement_score'] = (
            df['assignments_submitted'] * 0.3 +
            (df['projects_completed'] / 20 * 100) * 0.25 +
            (df['total_activities'] / 50 * 100) * 0.25 +
            df['attendance_rate'] * 0.2
        ).clip(0, 100)
        
        df['academic_struggle_score'] = (
            df['past_failures'] * 15 +
            (10 - df['cgpa']) * 10 +
            (100 - df['attendance_rate']) * 0.5 +
            (100 - df['assignments_submitted']) * 0.3
        )
        
        df['study_effectiveness'] = df['assignments_submitted'] / (df['study_hours_per_week'] + 1)
        df['academic_momentum'] = (df['attendance_rate'] / 100) * df['cgpa']
        df['workload_balance'] = df['study_hours_per_week'] / (df['total_activities'] + 1)
        
        # Interaction features
        df['cgpa_attendance_interaction'] = df['cgpa'] * (df['attendance_rate'] / 100)
        df['income_failures_interaction'] = df['family_income'] * (1 / (df['past_failures'] + 1))
        
        # Statistical features
        df['age_zscore'] = (df['age'] - 20) / 3  # Approximate population stats
        df['cgpa_zscore'] = (df['cgpa'] - 5) / 1.5
        
        return df
    
    def predict(self, data: Dict, model_name: str = 'best') -> Dict:
        """Make prediction with specified model"""
        
        # Preprocess input
        X = self.preprocess_single(data)
        
        # Select model
        if model_name == 'best' or model_name not in self.cache['all_models']:
            model = self.cache['best_model']
            model_used = self.cache['model_metadata'].get('best_model', 'best_model')
        else:
            model = self.cache['all_models'][model_name]
            model_used = model_name
        
        # Make predictions
        dropout_pred = int(model.predict(X)[0])
        dropout_proba = float(model.predict_proba(X)[0][1])
        
        return {
            'prediction': dropout_pred,
            'probability': dropout_proba,
            'model_used': model_used
        }
    
    def calculate_risk_factors(self, data: Dict, top_n: int = 5) -> List[Dict]:
        """Calculate top risk factors with detailed analysis"""
        
        risk_factors = []
        importance_dict = {}
        
        # Get feature importance
        if 'tree_based' in self.cache['feature_importance']:
            importance_dict = {
                item['feature']: item['importance'] 
                for item in self.cache['feature_importance']['tree_based']
            }
        
        # Define thresholds for key features
        thresholds = {
            'attendance_rate': {'value': 75, 'direction': 'above'},
            'cgpa': {'value': 5.0, 'direction': 'above'},
            'past_failures': {'value': 2, 'direction': 'below'},
            'study_hours_per_week': {'value': 10, 'direction': 'above'},
            'assignments_submitted': {'value': 80, 'direction': 'above'},
            'family_income': {'value': 50000, 'direction': 'above'},
            'engagement_score': {'value': 60, 'direction': 'above'},
            'academic_struggle_score': {'value': 50, 'direction': 'below'},
        }
        
        for feature, threshold_info in thresholds.items():
            if feature in data:
                value = float(data[feature])
                threshold = threshold_info['value']
                direction = threshold_info['direction']
                importance = importance_dict.get(feature, 0.05)
                
                # Determine if it's a risk
                if direction == 'above':
                    is_risk = value < threshold
                    deviation = threshold - value if is_risk else 0
                else:
                    is_risk = value > threshold
                    deviation = value - threshold if is_risk else 0
                
                # Calculate impact score
                if is_risk:
                    impact_score = importance * 100 * (1 + min(deviation / threshold, 1))
                else:
                    impact_score = importance * 50  # Positive factors have lower impact scores
                
                risk_factors.append({
                    'feature_name': feature,
                    'feature_value': value,
                    'threshold': threshold,
                    'importance': float(importance),
                    'impact_score': float(impact_score),
                    'is_risk': is_risk,
                    'direction': direction,
                    'status': 'AT_RISK' if is_risk else 'HEALTHY',
                    'description': self._get_risk_description(feature, value, threshold, direction, is_risk)
                })
        
        # Sort by impact score and return top N
        risk_factors.sort(key=lambda x: x['impact_score'], reverse=True)
        return risk_factors[:top_n]
    
    def _get_risk_description(self, feature: str, value: float, threshold: float, 
                             direction: str, is_risk: bool) -> str:
        """Generate human-readable risk description"""
        
        feature_names = {
            'attendance_rate': 'Attendance Rate',
            'cgpa': 'CGPA',
            'past_failures': 'Past Failures',
            'study_hours_per_week': 'Weekly Study Hours',
            'assignments_submitted': 'Assignment Completion Rate',
            'family_income': 'Family Income',
            'engagement_score': 'Student Engagement Score',
            'academic_struggle_score': 'Academic Struggle Score'
        }
        
        fname = feature_names.get(feature, feature.replace('_', ' ').title())
        
        if is_risk:
            if direction == 'above':
                return f"{fname}: {value:.1f} (Below recommended {threshold:.1f})"
            else:
                return f"{fname}: {value:.1f} (Above recommended {threshold:.1f})"
        else:
            return f"{fname}: {value:.1f} (Within healthy range)"
    
    def get_risk_category(self, risk_score: int) -> Tuple[str, int, str]:
        """Determine risk category, level, and color"""
        
        if risk_score < 25:
            return 'LOW', 1, '#22c55e'
        elif risk_score < 50:
            return 'MEDIUM', 2, '#eab308'
        elif risk_score < 75:
            return 'HIGH', 3, '#f97316'
        else:
            return 'CRITICAL', 4, '#ef4444'
    
    def get_recommended_interventions(self, risk_category: str, risk_factors: List[Dict]) -> List[Dict]:
        """Generate recommended interventions based on risk factors"""
        
        interventions = []
        
        # Category-based interventions
        category_interventions = {
            'LOW': [
                {'type': 'monitoring', 'priority': 'low', 'action': 'Continue regular monitoring'},
                {'type': 'positive_reinforcement', 'priority': 'low', 'action': 'Acknowledge good performance'}
            ],
            'MEDIUM': [
                {'type': 'academic_support', 'priority': 'medium', 'action': 'Provide tutoring resources'},
                {'type': 'counseling', 'priority': 'medium', 'action': 'Schedule check-in meeting'},
                {'type': 'study_groups', 'priority': 'medium', 'action': 'Recommend peer study groups'}
            ],
            'HIGH': [
                {'type': 'intensive_tutoring', 'priority': 'high', 'action': 'Assign dedicated tutor'},
                {'type': 'academic_counseling', 'priority': 'high', 'action': 'Weekly counseling sessions'},
                {'type': 'parent_meeting', 'priority': 'high', 'action': 'Schedule parent-teacher conference'},
                {'type': 'attendance_monitoring', 'priority': 'high', 'action': 'Daily attendance tracking'}
            ],
            'CRITICAL': [
                {'type': 'emergency_intervention', 'priority': 'critical', 'action': 'Immediate intervention required'},
                {'type': 'academic_probation', 'priority': 'critical', 'action': 'Place on academic support plan'},
                {'type': 'intensive_counseling', 'priority': 'critical', 'action': 'Daily counseling sessions'},
                {'type': 'financial_assistance', 'priority': 'critical', 'action': 'Evaluate financial aid options'},
                {'type': 'parent_guardian_contact', 'priority': 'critical', 'action': 'Immediate family contact'}
            ]
        }
        
        interventions.extend(category_interventions.get(risk_category, []))
        
        # Risk-factor specific interventions
        for rf in risk_factors[:3]:  # Top 3 risk factors
            if rf['is_risk']:
                feature = rf['feature_name']
                
                if feature == 'attendance_rate':
                    interventions.append({
                        'type': 'attendance_intervention',
                        'priority': 'high',
                        'action': f"Address attendance issues (current: {rf['feature_value']:.1f}%)",
                        'target': 'Improve to 85%+'
                    })
                elif feature == 'cgpa':
                    interventions.append({
                        'type': 'academic_support',
                        'priority': 'high',
                        'action': f"Academic support for CGPA improvement (current: {rf['feature_value']:.2f})",
                        'target': 'Improve to 6.0+'
                    })
                elif feature == 'past_failures':
                    interventions.append({
                        'type': 'remedial_classes',
                        'priority': 'high',
                        'action': f"Remedial support for failed subjects (failures: {rf['feature_value']:.0f})",
                        'target': 'Clear all backlogs'
                    })
                elif feature == 'study_hours_per_week':
                    interventions.append({
                        'type': 'time_management',
                        'priority': 'medium',
                        'action': f"Time management coaching (current: {rf['feature_value']:.1f} hrs/week)",
                        'target': 'Increase to 15+ hours/week'
                    })
        
        return interventions


def load_models_and_artifacts():
    """Load all models and preprocessing artifacts"""
    logger.info("Loading models and artifacts...")
    
    try:
        # Load best model
        MODEL_CACHE['best_model'] = joblib.load('models/best_model.pkl')
        logger.info("✓ Loaded best model")
        
        # Try to load all models
        model_files = {
            'RandomForest': 'models/randomforest_model.pkl',
            'GradientBoosting': 'models/gradientboosting_model.pkl',
            'LogisticRegression': 'models/logisticregression_model.pkl',
            'SVM': 'models/svm_model.pkl',
            'Ensemble': 'models/ensemble_model.pkl'
        }
        
        for name, path in model_files.items():
            if os.path.exists(path):
                MODEL_CACHE['all_models'][name] = joblib.load(path)
                logger.info(f"✓ Loaded {name} model")
        
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise
    
    try:
        # Load preprocessing artifacts
        MODEL_CACHE['scaler'] = joblib.load('models/scaler.pkl')
        MODEL_CACHE['label_encoders'] = joblib.load('models/label_encoders.pkl')
        
        with open('models/feature_names.json', 'r') as f:
            MODEL_CACHE['feature_names'] = json.load(f)
        
        with open('models/feature_importance.json', 'r') as f:
            MODEL_CACHE['feature_importance'] = json.load(f)
        
        with open('models/model_metadata.json', 'r') as f:
            MODEL_CACHE['model_metadata'] = json.load(f)
        
        logger.info("✓ Loaded all preprocessing artifacts")
        
    except Exception as e:
        logger.error(f"Failed to load artifacts: {e}")
        raise
    
    # Try to load config (optional)
    try:
        if os.path.exists('config.json'):
            with open('config.json', 'r') as f:
                MODEL_CACHE['config'] = json.load(f)
            logger.info("✓ Loaded configuration")
    except Exception as e:
        logger.warning(f"Config not loaded: {e}")
        MODEL_CACHE['config'] = {}
    
    logger.info("="*80)
    logger.info("MODEL LOADING COMPLETE")
    logger.info(f"Best Model: {MODEL_CACHE['model_metadata'].get('best_model', 'unknown')}")
    logger.info(f"Feature Count: {len(MODEL_CACHE['feature_names'])}")
    logger.info(f"Available Models: {list(MODEL_CACHE['all_models'].keys())}")
    logger.info("="*80)


# Initialize predictor
predictor = None


def require_model(f):
    """Decorator to ensure model is loaded"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if MODEL_CACHE['best_model'] is None:
            return jsonify({
                'error': 'Model not loaded',
                'message': 'Server is not ready. Please ensure models are trained.'
            }), 503
        return f(*args, **kwargs)
    return decorated_function


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/')
def index():
    """Serve the hybrid frontend with brutalism design and working functionality"""
    return send_file('frontend/hybrid-index.html')

@app.route('/api/simple')
def simple_frontend():
    """Serve the simple frontend"""
    return send_file('static/index.html')


@app.route('/api/students', methods=['GET'])
def get_students():
    """Get list of students from dataset"""
    try:
        # Read the readable data file
        df = pd.read_csv('data/cleaned_data_readable.csv')
        
        # Get pagination parameters
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 10))
        
        # Calculate pagination
        total = len(df)
        start = (page - 1) * per_page
        end = start + per_page
        
        # Get subset of data
        students_data = df.iloc[start:end].to_dict('records')
        
        # Format response
        response = {
            'students': students_data,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': total,
                'pages': (total + per_page - 1) // per_page
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error loading students: {e}")
        return jsonify({
            'error': 'Failed to load students',
            'message': str(e)
        }), 500


@app.route('/api/students/<student_id>', methods=['GET'])
def get_student(student_id):
    """Get single student data"""
    try:
        df = pd.read_csv('data/cleaned_data_readable.csv')
        student = df[df['student_id'] == int(student_id)].to_dict('records')
        
        if not student:
            return jsonify({'error': 'Student not found'}), 404
        
        return jsonify(student[0])
        
    except Exception as e:
        logger.error(f"Error loading student: {e}")
        return jsonify({
            'error': 'Failed to load student',
            'message': str(e)
        }), 500


@app.route('/api/dataset-info', methods=['GET'])
def get_dataset_info():
    """Get information about the dataset"""
    try:
        df = pd.read_csv('data/cleaned_data_readable.csv')
        
        # Drop the engineered features for stats
        base_columns = ['student_id', 'gender', 'department', 'scholarship', 
                       'parental_education', 'extra_curricular', 'age', 'cgpa', 
                       'attendance_rate', 'family_income', 'past_failures',
                       'study_hours_per_week', 'assignments_submitted', 
                       'projects_completed', 'total_activities', 'sports_participation', 'dropout']
        
        # Calculate statistics
        dropout_rate = df['dropout'].mean() * 100
        
        stats = {
            'total_students': len(df),
            'dropout_rate': f"{dropout_rate:.2f}%",
            'avg_cgpa': float(df['cgpa'].mean()),
            'avg_attendance': float(df['attendance_rate'].mean()),
            'avg_age': float(df['age'].mean()),
            'department_distribution': df['department'].value_counts().to_dict(),
            'gender_distribution': df['gender'].value_counts().to_dict(),
            'columns': list(df.columns)
        }
        
        return jsonify(stats)
        
    except Exception as e:
        logger.error(f"Error loading dataset info: {e}")
        return jsonify({
            'error': 'Failed to load dataset info',
            'message': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if MODEL_CACHE['best_model'] is not None else 'degraded',
        'model_loaded': MODEL_CACHE['best_model'] is not None,
        'best_model': MODEL_CACHE['model_metadata'].get('best_model', 'unknown'),
        'available_models': list(MODEL_CACHE['all_models'].keys()),
        'feature_count': len(MODEL_CACHE['feature_names']),
        'timestamp': datetime.now().isoformat(),
        'version': 'v2.0'
    })


@app.route('/api/predict', methods=['POST'])
@require_model
def predict_single():
    """Single student prediction endpoint"""
    try:
        data = request.json
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        student_id = data.get('student_id', 'unknown')
        model_name = data.get('model', 'best')
        
        # Make prediction
        prediction_result = predictor.predict(data, model_name)
        
        # Calculate risk
        risk_score = int(prediction_result['probability'] * 100)
        risk_category, risk_level, risk_color = predictor.get_risk_category(risk_score)
        
        # Calculate risk factors
        risk_factors = predictor.calculate_risk_factors(data)
        
        # Get interventions
        interventions = predictor.get_recommended_interventions(risk_category, risk_factors)
        
        # Generate AI advice (if available)
        ai_advice = None
        if GEMINI_AVAILABLE:
            try:
                ai_advice = generate_personalized_advice(data, risk_factors, risk_score, risk_category)
            except Exception as e:
                logger.warning(f"Gemini advice generation failed: {e}")
                ai_advice = "AI advice temporarily unavailable"
        
        # Build response
        response = {
            'student_id': student_id,
            'prediction': {
                'dropout_probability': prediction_result['probability'],
                'dropout_prediction': prediction_result['prediction'],
                'dropout_prediction_label': 'At Risk' if prediction_result['prediction'] == 1 else 'Not At Risk',
                'model_used': prediction_result['model_used']
            },
            'risk_assessment': {
                'risk_score': risk_score,
                'risk_category': risk_category,
                'risk_level': risk_level,
                'risk_color': risk_color,
                'confidence_score': float(MODEL_CACHE['model_metadata'].get('best_roc_auc', 0.85))
            },
            'risk_factors': risk_factors,
            'recommended_interventions': interventions,
            'ai_advice': ai_advice,
            'metadata': {
                'prediction_timestamp': datetime.now().isoformat(),
                'model_version': 'v2.0',
                'feature_count': len(MODEL_CACHE['feature_names'])
            }
        }
        
        logger.info(f"Prediction made for student {student_id}: {risk_category} risk")
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}\n{traceback.format_exc()}")
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e),
            'details': traceback.format_exc()
        }), 500


@app.route('/api/predict/batch', methods=['POST'])
@require_model
def predict_batch():
    """Batch prediction endpoint"""
    try:
        data = request.json
        students = data.get('students', [])
        
        if not students:
            return jsonify({'error': 'No students provided'}), 400
        
        predictions = []
        risk_distribution = {'LOW': 0, 'MEDIUM': 0, 'HIGH': 0, 'CRITICAL': 0}
        total_at_risk = 0
        
        for student in students:
            try:
                # Make prediction
                result = predictor.predict(student)
                risk_score = int(result['probability'] * 100)
                risk_category, risk_level, risk_color = predictor.get_risk_category(risk_score)
                
                predictions.append({
                    'student_id': student.get('student_id', 'unknown'),
                    'dropout_probability': result['probability'],
                    'dropout_prediction': result['prediction'],
                    'risk_score': risk_score,
                    'risk_category': risk_category,
                    'risk_level': risk_level,
                    'risk_color': risk_color
                })
                
                risk_distribution[risk_category] += 1
                if risk_score > 50:
                    total_at_risk += 1
                    
            except Exception as e:
                logger.warning(f"Failed to process student {student.get('student_id')}: {e}")
                continue
        
        # Calculate summary statistics
        if predictions:
            avg_risk = sum(p['risk_score'] for p in predictions) / len(predictions)
            high_risk_count = sum(1 for p in predictions if p['risk_category'] in ['HIGH', 'CRITICAL'])
        else:
            avg_risk = 0
            high_risk_count = 0
        
        response = {
            'summary': {
                'total_students': len(predictions),
                'total_at_risk': total_at_risk,
                'percentage_at_risk': (total_at_risk / len(predictions) * 100) if predictions else 0,
                'average_risk_score': avg_risk,
                'high_risk_count': high_risk_count,
                'risk_distribution': risk_distribution
            },
            'predictions': predictions,
            'metadata': {
                'prediction_date': datetime.now().isoformat(),
                'model_used': MODEL_CACHE['model_metadata'].get('best_model', 'unknown')
            }
        }
        
        logger.info(f"Batch prediction completed: {len(predictions)} students processed")
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({
            'error': 'Batch prediction failed',
            'message': str(e)
        }), 500


@app.route('/api/simulate', methods=['POST'])
@require_model
def simulate_whatif():
    """What-if scenario simulation endpoint"""
    try:
        data = request.json
        student_id = data.get('student_id', 'unknown')
        current_data = data.get('current_data')
        modified_data = data.get('modified_data')
        
        if not current_data or not modified_data:
            return jsonify({'error': 'Both current_data and modified_data required'}), 400
        
        # Predict with current data
        orig_result = predictor.predict(current_data)
        orig_risk = int(orig_result['probability'] * 100)
        orig_category, _, _ = predictor.get_risk_category(orig_risk)
        
        # Predict with modified data
        simulated_data = {**current_data, **modified_data}
        new_result = predictor.predict(simulated_data)
        new_risk = int(new_result['probability'] * 100)
        new_category, new_level, new_color = predictor.get_risk_category(new_risk)
        
        # Calculate impact
        risk_reduction = orig_risk - new_risk
        risk_reduction_percent = (risk_reduction / max(orig_risk, 1)) * 100
        
        # Analyze impact of each change
        impact_breakdown = []
        for feature, new_value in modified_data.items():
            old_value = current_data.get(feature, 0)
            impact_breakdown.append({
                'feature': feature,
                'old_value': old_value,
                'new_value': new_value,
                'change': new_value - old_value if isinstance(new_value, (int, float)) else 'N/A',
                'change_description': f"{old_value} → {new_value}"
            })
        
        response = {
            'student_id': student_id,
            'original': {
                'risk_score': orig_risk,
                'risk_category': orig_category,
                'dropout_probability': orig_result['probability']
            },
            'simulated': {
                'risk_score': new_risk,
                'risk_category': new_category,
                'risk_level': new_level,
                'risk_color': new_color,
                'dropout_probability': new_result['probability']
            },
            'impact': {
                'risk_reduction': risk_reduction,
                'risk_reduction_percent': risk_reduction_percent,
                'category_change': f"{orig_category} → {new_category}",
                'improved': risk_reduction > 0
            },
            'changes_made': impact_breakdown,
            'metadata': {
                'simulation_timestamp': datetime.now().isoformat()
            }
        }
        
        logger.info(f"Simulation for student {student_id}: {risk_reduction} point reduction")
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Simulation error: {str(e)}")
        return jsonify({
            'error': 'Simulation failed',
            'message': str(e)
        }), 500


@app.route('/api/feature-importance', methods=['GET'])
@require_model
def get_feature_importance():
    """Get feature importance rankings"""
    try:
        importance_type = request.args.get('type', 'all')
        top_n = int(request.args.get('top_n', 20))
        
        result = {}
        
        if importance_type in ['all', 'tree'] and 'tree_based' in MODEL_CACHE['feature_importance']:
            tree_importance = MODEL_CACHE['feature_importance']['tree_based'][:top_n]
            result['tree_based'] = tree_importance
        
        if importance_type in ['all', 'shap'] and 'shap' in MODEL_CACHE['feature_importance']:
            shap_importance = MODEL_CACHE['feature_importance']['shap'][:top_n]
            result['shap'] = shap_importance
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Feature importance error: {str(e)}")
        return jsonify({
            'error': 'Failed to get feature importance',
            'message': str(e)
        }), 500


@app.route('/api/models', methods=['GET'])
def get_available_models():
    """Get list of available models and their performance"""
    try:
        # Load all metrics
        if os.path.exists('models/all_metrics.json'):
            with open('models/all_metrics.json', 'r') as f:
                all_metrics = json.load(f)
        else:
            all_metrics = {}
        
        models_info = []
        for name, metrics in all_metrics.items():
            models_info.append({
                'name': name,
                'is_best': name == MODEL_CACHE['model_metadata'].get('best_model'),
                'roc_auc': metrics.get('roc_auc', 0),
                'accuracy': metrics.get('test_accuracy', 0),
                'f1_score': metrics.get('f1_score', 0),
                'precision': metrics.get('precision', 0),
                'recall': metrics.get('recall', 0)
            })
        
        # Sort by ROC-AUC
        models_info.sort(key=lambda x: x['roc_auc'], reverse=True)
        
        return jsonify({
            'models': models_info,
            'metadata': MODEL_CACHE['model_metadata']
        })
        
    except Exception as e:
        logger.error(f"Models info error: {str(e)}")
        return jsonify({
            'error': 'Failed to get models information',
            'message': str(e)
        }), 500


@app.route('/api/analytics', methods=['GET'])
def get_analytics():
    """Get overall analytics from training data"""
    try:
        # Try to load processed data first, fallback to cleaned data
        data_files = [
            'data/processed_data.csv',
            'data/cleaned_data_encoded.csv',
            'data/cleaned_data.csv'
        ]
        
        df = None
        for file_path in data_files:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                break
        
        if df is None:
            return jsonify({'error': 'No data file found'}), 404
        
        # Calculate analytics
        total_students = len(df)
        at_risk = len(df[df['dropout'] == 1]) if 'dropout' in df.columns else 0
        
        analytics = {
            'overview': {
                'total_students': total_students,
                'at_risk_count': at_risk,
                'retained_count': total_students - at_risk,
                'at_risk_percentage': (at_risk / total_students * 100) if total_students > 0 else 0,
                'retention_rate': ((total_students - at_risk) / total_students * 100) if total_students > 0 else 0
            },
            'academic_metrics': {
                'average_cgpa': float(df['cgpa'].mean()) if 'cgpa' in df.columns else 0,
                'average_attendance': float(df['attendance_rate'].mean()) if 'attendance_rate' in df.columns else 0,
                'average_study_hours': float(df['study_hours_per_week'].mean()) if 'study_hours_per_week' in df.columns else 0,
                'average_assignments_completed': float(df['assignments_submitted'].mean()) if 'assignments_submitted' in df.columns else 0
            },
            'risk_indicators': {}
        }
        
        # Calculate risk indicator distributions
        if 'attendance_rate' in df.columns:
            analytics['risk_indicators']['low_attendance'] = int((df['attendance_rate'] < 75).sum())
        if 'cgpa' in df.columns:
            analytics['risk_indicators']['low_cgpa'] = int((df['cgpa'] < 5.0).sum())
        if 'past_failures' in df.columns:
            analytics['risk_indicators']['high_failures'] = int((df['past_failures'] > 2).sum())
        
        # Demographics
        if 'gender' in df.columns and 'department' in df.columns:
            try:
                # Load label encoders to decode
                analytics['demographics'] = {
                    'departments': df['department'].value_counts().to_dict(),
                    'gender_distribution': df['gender'].value_counts().to_dict()
                }
            except:
                pass
        
        return jsonify(analytics)
        
    except Exception as e:
        logger.error(f"Analytics error: {str(e)}")
        return jsonify({
            'error': 'Analytics calculation failed',
            'message': str(e)
        }), 500


@app.route('/api/analytics/risk-trends', methods=['GET'])
def get_risk_trends():
    """Get risk trends and distributions"""
    try:
        # Load data
        if os.path.exists('data/processed_data.csv'):
            df = pd.read_csv('data/processed_data.csv')
        else:
            return jsonify({'error': 'Data not found'}), 404
        
        # Make predictions for all students
        X = df.drop('dropout', axis=1, errors='ignore')
        y_true = df['dropout'] if 'dropout' in df.columns else None
        
        predictions = MODEL_CACHE['best_model'].predict_proba(X)[:, 1]
        risk_scores = (predictions * 100).astype(int)
        
        # Categorize risks
        risk_categories = []
        for score in risk_scores:
            if score < 25:
                risk_categories.append('LOW')
            elif score < 50:
                risk_categories.append('MEDIUM')
            elif score < 75:
                risk_categories.append('HIGH')
            else:
                risk_categories.append('CRITICAL')
        
        risk_distribution = pd.Series(risk_categories).value_counts().to_dict()
        
        # Risk score distribution
        risk_bins = [0, 25, 50, 75, 100]
        risk_labels = ['0-25', '25-50', '50-75', '75-100']
        risk_histogram = pd.cut(risk_scores, bins=risk_bins, labels=risk_labels).value_counts().to_dict()
        
        response = {
            'risk_distribution': risk_distribution,
            'risk_score_histogram': risk_histogram,
            'statistics': {
                'mean_risk_score': float(np.mean(risk_scores)),
                'median_risk_score': float(np.median(risk_scores)),
                'std_risk_score': float(np.std(risk_scores)),
                'min_risk_score': int(np.min(risk_scores)),
                'max_risk_score': int(np.max(risk_scores))
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Risk trends error: {str(e)}")
        return jsonify({
            'error': 'Failed to calculate risk trends',
            'message': str(e)
        }), 500


@app.route('/api/compare-students', methods=['POST'])
@require_model
def compare_students():
    """Compare multiple students side by side"""
    try:
        data = request.json
        students = data.get('students', [])
        
        if len(students) < 2:
            return jsonify({'error': 'At least 2 students required for comparison'}), 400
        
        comparisons = []
        
        for student in students:
            result = predictor.predict(student)
            risk_score = int(result['probability'] * 100)
            risk_category, risk_level, risk_color = predictor.get_risk_category(risk_score)
            risk_factors = predictor.calculate_risk_factors(student, top_n=3)
            
            comparisons.append({
                'student_id': student.get('student_id', 'unknown'),
                'risk_score': risk_score,
                'risk_category': risk_category,
                'dropout_probability': result['probability'],
                'top_risk_factors': [rf['feature_name'] for rf in risk_factors],
                'key_metrics': {
                    'cgpa': student.get('cgpa', 0),
                    'attendance_rate': student.get('attendance_rate', 0),
                    'study_hours_per_week': student.get('study_hours_per_week', 0),
                    'past_failures': student.get('past_failures', 0)
                }
            })
        
        # Find student with highest/lowest risk
        highest_risk = max(comparisons, key=lambda x: x['risk_score'])
        lowest_risk = min(comparisons, key=lambda x: x['risk_score'])
        
        response = {
            'comparisons': comparisons,
            'summary': {
                'highest_risk_student': highest_risk['student_id'],
                'highest_risk_score': highest_risk['risk_score'],
                'lowest_risk_student': lowest_risk['student_id'],
                'lowest_risk_score': lowest_risk['risk_score'],
                'risk_score_range': highest_risk['risk_score'] - lowest_risk['risk_score']
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Student comparison error: {str(e)}")
        return jsonify({
            'error': 'Comparison failed',
            'message': str(e)
        }), 500


@app.route('/api/export/report', methods=['POST'])
@require_model
def export_report():
    """Generate and export detailed report"""
    try:
        data = request.json
        student_id = data.get('student_id')
        student_data = data.get('student_data')
        
        if not student_data:
            return jsonify({'error': 'Student data required'}), 400
        
        # Generate full prediction
        result = predictor.predict(student_data)
        risk_score = int(result['probability'] * 100)
        risk_category, risk_level, risk_color = predictor.get_risk_category(risk_score)
        risk_factors = predictor.calculate_risk_factors(student_data, top_n=10)
        interventions = predictor.get_recommended_interventions(risk_category, risk_factors)
        
        report = {
            'report_id': f"RPT-{student_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            'generated_at': datetime.now().isoformat(),
            'student_id': student_id,
            'executive_summary': {
                'risk_category': risk_category,
                'risk_score': risk_score,
                'dropout_probability': result['probability'],
                'recommendation': 'Immediate intervention required' if risk_category in ['HIGH', 'CRITICAL'] else 'Monitor closely'
            },
            'detailed_analysis': {
                'prediction': result,
                'risk_assessment': {
                    'score': risk_score,
                    'category': risk_category,
                    'level': risk_level,
                    'color': risk_color
                },
                'risk_factors': risk_factors,
                'student_profile': {
                    'academic': {
                        'cgpa': student_data.get('cgpa', 0),
                        'attendance_rate': student_data.get('attendance_rate', 0),
                        'past_failures': student_data.get('past_failures', 0)
                    },
                    'engagement': {
                        'study_hours_per_week': student_data.get('study_hours_per_week', 0),
                        'assignments_submitted': student_data.get('assignments_submitted', 0),
                        'projects_completed': student_data.get('projects_completed', 0),
                        'total_activities': student_data.get('total_activities', 0)
                    }
                }
            },
            'recommendations': {
                'interventions': interventions,
                'priority_actions': [i for i in interventions if i.get('priority') in ['high', 'critical']][:5],
                'monitoring_frequency': 'Daily' if risk_category == 'CRITICAL' else 'Weekly' if risk_category == 'HIGH' else 'Monthly'
            },
            'metadata': {
                'model_used': result['model_used'],
                'model_confidence': MODEL_CACHE['model_metadata'].get('best_roc_auc', 0.85),
                'report_version': 'v2.0'
            }
        }
        
        return jsonify(report)
        
    except Exception as e:
        logger.error(f"Report generation error: {str(e)}")
        return jsonify({
            'error': 'Report generation failed',
            'message': str(e)
        }), 500


@app.route('/api/validate', methods=['POST'])
def validate_input():
    """Validate student input data"""
    try:
        data = request.json
        errors = []
        warnings = []
        
        # Required fields
        required_fields = ['age', 'cgpa', 'attendance_rate', 'gender', 'department']
        for field in required_fields:
            if field not in data or data[field] is None:
                errors.append(f"Missing required field: {field}")
        
        # Validate ranges
        validations = {
            'age': (15, 35, 'Age'),
            'cgpa': (0, 10, 'CGPA'),
            'attendance_rate': (0, 100, 'Attendance Rate'),
            'study_hours_per_week': (0, 168, 'Study Hours'),
            'past_failures': (0, 20, 'Past Failures'),
            'assignments_submitted': (0, 100, 'Assignment Completion'),
            'family_income': (0, 10000000, 'Family Income')
        }
        
        for field, (min_val, max_val, label) in validations.items():
            if field in data:
                value = data[field]
                if not isinstance(value, (int, float)):
                    errors.append(f"{label} must be a number")
                elif value < min_val or value > max_val:
                    errors.append(f"{label} must be between {min_val} and {max_val}")
        
        # Check for warning conditions
        if 'cgpa' in data and data['cgpa'] < 4.0:
            warnings.append("CGPA is below 4.0 - high risk indicator")
        if 'attendance_rate' in data and data['attendance_rate'] < 75:
            warnings.append("Attendance is below 75% - high risk indicator")
        if 'past_failures' in data and data['past_failures'] > 3:
            warnings.append("Multiple past failures detected - high risk indicator")
        
        is_valid = len(errors) == 0
        
        return jsonify({
            'valid': is_valid,
            'errors': errors,
            'warnings': warnings,
            'data_quality_score': 1.0 if is_valid else 0.5
        })
        
    except Exception as e:
        logger.error(f"Validation error: {str(e)}")
        return jsonify({
            'error': 'Validation failed',
            'message': str(e)
        }), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({
        'error': 'Endpoint not found',
        'message': 'The requested API endpoint does not exist'
    }), 404


@app.errorhandler(500)
def internal_error(e):
    logger.error(f"Internal server error: {str(e)}")
    return jsonify({
        'error': 'Internal server error',
        'message': 'An unexpected error occurred'
    }), 500


# ============================================================================
# STARTUP
# ============================================================================

if __name__ == '__main__':
    # Load models on startup
    try:
        load_models_and_artifacts()
        predictor = ModelPredictor(MODEL_CACHE)
        logger.info("✓ Predictor initialized successfully")
    except Exception as e:
        logger.error(f"FATAL: Failed to initialize: {e}")
        logger.error("Please ensure models are trained before starting the API")
        exit(1)
    
    # Get configuration
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    
    logger.info("="*80)
    logger.info("STARTING FLASK API SERVER")
    logger.info(f"Port: {port}")
    logger.info(f"Debug: {debug}")
    logger.info("="*80)
    
    # Run app
    app.run(
        host='0.0.0.0',
        port=port,
        debug=debug,
        threaded=True
    )