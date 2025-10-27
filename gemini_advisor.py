import google.generativeai as genai
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import hashlib
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Gemini
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    print("WARNING: GEMINI_API_KEY not found in .env file!")
    print("  Gemini AI advice will be disabled. Using enhanced fallback rules.")
    GEMINI_AVAILABLE = False
else:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        # Use the latest Gemini model
        model = genai.GenerativeModel(
            'gemini-1.5-pro',
            generation_config={
                'temperature': 0.7,
                'top_p': 0.95,
                'top_k': 40,
                'max_output_tokens': 2048,
            }
        )
        GEMINI_AVAILABLE = True
        print("Gemini AI initialized successfully")
    except Exception as e:
        print(f"WARNING: Gemini initialization failed: {e}")
        GEMINI_AVAILABLE = False

# Enhanced cache with TTL (in production, use Redis)
advice_cache = {}
CACHE_TTL_HOURS = 24


class GeminiAdvisor:
    """Enhanced AI advisor using Gemini with smart fallbacks"""
    
    def __init__(self):
        self.cache = advice_cache
        self.cache_ttl = timedelta(hours=CACHE_TTL_HOURS)
        
    def generate_advice(self, student_data: Dict, risk_factors: List[Dict], 
                       risk_score: int, risk_category: str) -> Dict:
        """
        Generate personalized advice using Gemini AI with fallback
        
        Args:
            student_data: Student profile data
            risk_factors: List of identified risk factors
            risk_score: Dropout risk score (0-100)
            risk_category: Risk category (LOW, MEDIUM, HIGH, CRITICAL)
            
        Returns:
            Dictionary with personalized advice and recommendations
        """
        
        # Generate cache key
        cache_key = self._generate_cache_key(student_data, risk_score)
        
        # Check cache
        cached_advice = self._get_cached_advice(cache_key)
        if cached_advice:
            print("Using cached advice")
            return cached_advice
        
        # Try Gemini AI first
        if GEMINI_AVAILABLE:
            try:
                advice = self._generate_gemini_advice(
                    student_data, risk_factors, risk_score, risk_category
                )
                
                # Validate and enhance
                advice = self._validate_and_enhance_advice(advice, student_data, risk_factors)
                
                # Cache the result
                self._cache_advice(cache_key, advice)
                
                print("Generated Gemini AI advice")
                return advice
                
            except Exception as e:
                print(f"Gemini API error: {e}")
                print("Falling back to rule-based advice")
        
        # Fallback to rule-based advice
        advice = self._generate_fallback_advice(
            student_data, risk_factors, risk_score, risk_category
        )
        
        print("Generated rule-based advice")
        return advice
    
    def _generate_cache_key(self, student_data: Dict, risk_score: int) -> str:
        """Generate unique cache key for student"""
        student_id = student_data.get('student_id', 'unknown')
        
        # Include key factors in cache key
        key_factors = f"{student_id}_{risk_score}_{student_data.get('cgpa', 0)}_{student_data.get('attendance_rate', 0)}"
        
        # Hash for consistent key length
        return hashlib.md5(key_factors.encode()).hexdigest()
    
    def _get_cached_advice(self, cache_key: str) -> Optional[Dict]:
        """Retrieve cached advice if valid"""
        if cache_key in self.cache:
            cached = self.cache[cache_key]
            if datetime.now() - cached['timestamp'] < self.cache_ttl:
                return cached['advice']
            else:
                # Remove stale cache
                del self.cache[cache_key]
        return None
    
    def _cache_advice(self, cache_key: str, advice: Dict):
        """Cache advice with timestamp"""
        self.cache[cache_key] = {
            'advice': advice,
            'timestamp': datetime.now()
        }
        
        # Clean old cache entries (simple cleanup)
        if len(self.cache) > 1000:
            self._cleanup_cache()
    
    def _cleanup_cache(self):
        """Remove expired cache entries"""
        now = datetime.now()
        expired_keys = [
            key for key, value in self.cache.items()
            if now - value['timestamp'] > self.cache_ttl
        ]
        for key in expired_keys:
            del self.cache[key]
        print(f"Cleaned {len(expired_keys)} expired cache entries")
    
    def _generate_gemini_advice(self, student_data: Dict, risk_factors: List[Dict],
                               risk_score: int, risk_category: str) -> Dict:
        """Generate advice using Gemini AI"""
        
        # Build comprehensive context
        prompt = self._build_gemini_prompt(student_data, risk_factors, risk_score, risk_category)
        
        # Generate response
        response = model.generate_content(prompt)
        
        # Parse JSON response
        advice = self._parse_gemini_response(response.text)
        
        return advice
    
    def _build_gemini_prompt(self, student_data: Dict, risk_factors: List[Dict],
                            risk_score: int, risk_category: str) -> str:
        """Build detailed prompt for Gemini"""
        
            # Format risk factors  
        risk_factors_text = self._format_risk_factors(risk_factors)
        
        # Calculate engagement level
        engagement = self._calculate_engagement_level(student_data)
        
        # Determine academic standing
        academic_standing = self._determine_academic_standing(student_data)
        
        prompt = f"""You are Dr. Sarah Chen, a renowned academic advisor with 15+ years of experience in student success and dropout prevention. You have a proven track record of helping at-risk students achieve their academic goals.

STUDENT PROFILE:
================
Student ID: {student_data.get('student_id', 'Anonymous')}
Academic Year: {self._estimate_academic_year(student_data.get('age', 20))}
Department: {student_data.get('department', 'N/A')}

ACADEMIC PERFORMANCE:
- CGPA: {student_data.get('cgpa', 'N/A')}/10.0 ({academic_standing})
- Attendance Rate: {student_data.get('attendance_rate', 'N/A')}%
- Past Course Failures: {student_data.get('past_failures', 0)} courses
- Assignment Completion: {student_data.get('assignments_submitted', 'N/A')}%
- Projects Completed: {student_data.get('projects_completed', 'N/A')}

ENGAGEMENT & EFFORT:
- Study Hours/Week: {student_data.get('study_hours_per_week', 'N/A')} hours
- Extracurricular Activities: {student_data.get('total_activities', 0)} activities
- Extracurricular Participation: {'Yes' if student_data.get('extra_curricular') == 1 else 'No'}
- Sports Participation: {'Yes' if student_data.get('sports_participation') == 1 else 'No'}
- Overall Engagement: {engagement}

FINANCIAL & SUPPORT:
- Family Income: ₹{student_data.get('family_income', 'N/A'):,}
- Scholarship: {'Yes' if student_data.get('scholarship') == 1 else 'No'}
- Parental Education: {student_data.get('parental_education', 'N/A')}

DROPOUT RISK ANALYSIS:
======================
Risk Score: {risk_score}/100 ({risk_category} RISK)
Risk Level: {'🔴 CRITICAL - Immediate intervention required' if risk_category == 'CRITICAL' else '🟠 HIGH - Urgent attention needed' if risk_category == 'HIGH' else '🟡 MEDIUM - Action recommended' if risk_category == 'MEDIUM' else '🟢 LOW - Maintain current trajectory'}

TOP RISK FACTORS (Priority Order):
{risk_factors_text}

YOUR TASK:
==========
Analyze this student's situation deeply and provide personalized, actionable guidance. Consider their specific challenges, strengths, and circumstances.

Respond ONLY with valid JSON (no markdown, no code blocks):

{{
  "situation_analysis": {{
    "key_strengths": ["2-3 positive aspects to build upon"],
    "critical_concerns": ["2-3 most urgent issues"],
    "underlying_patterns": "deeper analysis of root causes (2-3 sentences)"
  }},
  "immediate_actions": [
    {{
      "action": "specific action with clear deadline",
      "priority": "CRITICAL|HIGH|MEDIUM",
      "deadline": "specific timeframe (e.g., 'within 48 hours', 'this week')",
      "expected_impact": "concrete outcome expected",
      "difficulty": "LOW|MEDIUM|HIGH"
    }}
  ],
  "short_term_goals": [
    {{
      "goal": "measurable goal for 4-8 weeks",
      "target_metric": "specific number/percentage to achieve",
      "action_steps": ["step 1", "step 2", "step 3"],
      "success_indicator": "how to measure success"
    }}
  ],
  "long_term_strategy": [
    {{
      "strategy": "sustained approach for semester/year",
      "rationale": "why this matters",
      "milestones": ["checkpoint 1", "checkpoint 2"]
    }}
  ],
  "support_resources": [
    {{
      "resource": "specific campus resource",
      "purpose": "how it helps this student",
      "action": "exact steps to access it",
      "priority": "HIGH|MEDIUM|LOW"
    }}
  ],
  "study_plan": {{
    "weekly_schedule": "recommended study hour distribution",
    "focus_areas": ["subject/skill 1", "subject/skill 2"],
    "techniques": ["specific study method 1", "specific study method 2"]
  }},
  "motivation_message": "personal, empathetic message that acknowledges their situation and inspires action (3-4 sentences)",
  "realistic_outcomes": {{
    "if_no_action": "likely scenario in 8-12 weeks",
    "if_minimal_effort": "scenario with some improvement",
    "if_full_commitment": "best case scenario with dedicated effort"
  }},
  "timeline_to_improvement": {{
    "initial_changes": "when first positive signs appear",
    "measurable_progress": "when significant metrics improve",
    "full_recovery": "when risk level substantially reduces"
  }},
  "success_probability": {{
    "with_recommended_actions": "percentage (e.g., 75%)",
    "key_success_factors": ["factor 1", "factor 2", "factor 3"]
  }}
}}

Guidelines:
- Be specific with numbers, deadlines, and metrics
- Prioritize the top 2-3 risk factors identified
- Consider financial constraints when making recommendations
- Be honest but encouraging - no false hope, but emphasize agency
- Recommend 3-4 immediate actions, 3-4 short-term goals, 2-3 long-term strategies
- All advice must be actionable within a college setting
"""
        
        return prompt
    
    def _format_risk_factors(self, risk_factors: List[Dict]) -> str:
        """Format risk factors for prompt"""
        lines = []
        for i, rf in enumerate(risk_factors[:5], 1):
            status_emoji = "[RISK]" if rf.get('is_risk') else "[OK]"
            lines.append(
                f"{i}. {status_emoji} {rf['feature_name'].replace('_', ' ').title()}: "
                f"{rf['feature_value']:.1f} (Impact Score: {rf['impact_score']:.1f}, "
                f"Status: {rf['status']})"
            )
            if 'description' in rf:
                lines.append(f"   - {rf['description']}")
        return "\n".join(lines)
    
    def _calculate_engagement_level(self, student_data: Dict) -> str:
        """Calculate overall engagement level"""
        engagement_score = 0
        
        # Study hours
        study_hours = student_data.get('study_hours_per_week', 0)
        if study_hours >= 20:
            engagement_score += 3
        elif study_hours >= 15:
            engagement_score += 2
        elif study_hours >= 10:
            engagement_score += 1
        
        # Activities
        activities = student_data.get('total_activities', 0)
        if activities >= 5:
            engagement_score += 2
        elif activities >= 3:
            engagement_score += 1
        
        # Attendance
        attendance = student_data.get('attendance_rate', 0)
        if attendance >= 90:
            engagement_score += 3
        elif attendance >= 80:
            engagement_score += 2
        elif attendance >= 70:
            engagement_score += 1
        
        # Assignment completion
        assignments = student_data.get('assignments_submitted', 0)
        if assignments >= 90:
            engagement_score += 2
        elif assignments >= 80:
            engagement_score += 1
        
        # Map to level
        if engagement_score >= 8:
            return "HIGH - Actively engaged"
        elif engagement_score >= 5:
            return "MEDIUM - Moderately engaged"
        elif engagement_score >= 2:
            return "LOW - Minimally engaged"
        else:
            return "VERY LOW - Disengaged"
    
    def _determine_academic_standing(self, student_data: Dict) -> str:
        """Determine academic standing based on CGPA"""
        cgpa = student_data.get('cgpa', 0)
        
        if cgpa >= 8.5:
            return "Excellent - Top performer"
        elif cgpa >= 7.5:
            return "Very Good - Strong performance"
        elif cgpa >= 6.5:
            return "Good - Above average"
        elif cgpa >= 5.5:
            return "Satisfactory - Average"
        elif cgpa >= 4.5:
            return "Below Average - Needs improvement"
        else:
            return "Poor - Critical concern"
    
    def _estimate_academic_year(self, age: int) -> str:
        """Estimate academic year from age"""
        if age <= 18:
            return "First Year"
        elif age <= 19:
            return "Second Year"
        elif age <= 20:
            return "Third Year"
        else:
            return "Final Year"
    
    def _parse_gemini_response(self, response_text: str) -> Dict:
        """Parse JSON from Gemini response"""
        try:
            # Try to find JSON in response
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            
            if json_start >= 0 and json_end > json_start:
                json_str = response_text[json_start:json_end]
                advice = json.loads(json_str)
                return advice
            else:
                raise ValueError("No JSON found in Gemini response")
                
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            print(f"Response preview: {response_text[:200]}...")
            raise
    
    def _validate_and_enhance_advice(self, advice: Dict, student_data: Dict,
                                    risk_factors: List[Dict]) -> Dict:
        """Validate and enhance AI-generated advice"""
        
        # Ensure all required keys exist
        required_keys = [
            'immediate_actions', 'short_term_goals', 'long_term_strategy',
            'support_resources', 'motivation_message'
        ]
        
        for key in required_keys:
            if key not in advice or not advice[key]:
                print(f"Missing or empty key: {key}, adding fallback")
                advice[key] = self._get_fallback_for_key(key, student_data, risk_factors)
        
        # Add metadata
        advice['generated_by'] = 'gemini_ai'
        advice['generation_timestamp'] = datetime.now().isoformat()
        
        return advice
    
    def _get_fallback_for_key(self, key: str, student_data: Dict,
                              risk_factors: List[Dict]) -> any:
        """Get fallback value for missing key"""
        
        fallbacks = {
            'immediate_actions': [
                "Schedule meeting with academic advisor within 48 hours",
                "Review course material and identify struggling areas",
                "Attend next office hours for challenging subjects"
            ],
            'short_term_goals': [
                "Improve attendance to 85% or higher",
                "Complete all pending assignments",
                "Achieve passing grades in all current courses"
            ],
            'long_term_strategy': [
                "Maintain consistent study schedule",
                "Build strong support network",
                "Develop effective time management habits"
            ],
            'support_resources': [
                "Academic Tutoring Center",
                "Student Counseling Services",
                "Department Academic Advisor"
            ],
            'motivation_message': "Your current challenges don't define your future success. With focused effort and the right support, you can turn this situation around."
        }
        
        return fallbacks.get(key, [])
    
    def _generate_fallback_advice(self, student_data: Dict, risk_factors: List[Dict],
                                 risk_score: int, risk_category: str) -> Dict:
        """Generate comprehensive rule-based advice"""
        
        advice = {
            'situation_analysis': self._analyze_situation(student_data, risk_factors),
            'immediate_actions': self._generate_immediate_actions(risk_factors, risk_category),
            'short_term_goals': self._generate_short_term_goals(risk_factors, student_data),
            'long_term_strategy': self._generate_long_term_strategy(risk_category),
            'support_resources': self._generate_support_resources(risk_factors, student_data),
            'study_plan': self._generate_study_plan(student_data),
            'motivation_message': self._generate_motivation_message(risk_score, risk_category, student_data),
            'realistic_outcomes': self._generate_outcome_scenarios(risk_score, risk_category),
            'timeline_to_improvement': self._generate_timeline(risk_score),
            'success_probability': self._calculate_success_probability(risk_score, student_data),
            'generated_by': 'rule_based',
            'generation_timestamp': datetime.now().isoformat()
        }
        
        return advice
    
    def _analyze_situation(self, student_data: Dict, risk_factors: List[Dict]) -> Dict:
        """Analyze student situation"""
        
        strengths = []
        concerns = []
        
        # Identify strengths
        if student_data.get('cgpa', 0) >= 6.5:
            strengths.append("Strong academic performance (CGPA > 6.5)")
        if student_data.get('attendance_rate', 0) >= 85:
            strengths.append("Excellent attendance record")
        if student_data.get('total_activities', 0) >= 5:
            strengths.append("Active in extracurricular activities")
        if student_data.get('scholarship') == 1:
            strengths.append("Scholarship recipient (demonstrates merit)")
        
        # Identify concerns from risk factors
        for rf in risk_factors[:3]:
            if rf.get('is_risk'):
                concerns.append(rf.get('description', rf['feature_name']))
        
        # If no strengths found, add generic ones
        if not strengths:
            strengths = ["Enrolled and attending classes", "Opportunity for improvement", "Access to campus resources"]
        
        # Analyze patterns
        low_engagement = student_data.get('study_hours_per_week', 0) < 10
        academic_struggle = student_data.get('cgpa', 0) < 5.0
        attendance_issue = student_data.get('attendance_rate', 0) < 75
        
        if low_engagement and academic_struggle:
            pattern = "Low engagement combined with academic difficulties suggests need for immediate support and structured study plan."
        elif attendance_issue and academic_struggle:
            pattern = "Poor attendance is likely contributing to academic performance issues. Addressing attendance should be top priority."
        elif student_data.get('past_failures', 0) > 2:
            pattern = "Multiple course failures indicate possible gaps in foundational knowledge or study strategies that need systematic addressal."
        else:
            pattern = "Challenges appear manageable with focused effort and appropriate support resources."
        
        return {
            'key_strengths': strengths[:3],
            'critical_concerns': concerns[:3] if concerns else ["Academic performance needs attention"],
            'underlying_patterns': pattern
        }
    
    def _generate_immediate_actions(self, risk_factors: List[Dict], risk_category: str) -> List[Dict]:
        """Generate immediate action items"""
        
        actions = []
        
        # Map risk factors to actions
        for rf in risk_factors[:3]:
            feature = rf['feature_name']
            value = rf['feature_value']
            
            if feature == 'attendance_rate' and value < 80:
                actions.append({
                    'action': f"Commit to attending ALL classes this week. Current: {value:.0f}%, Target: 100%",
                    'priority': 'CRITICAL' if value < 70 else 'HIGH',
                    'deadline': 'This week',
                    'expected_impact': '5-10% risk reduction',
                    'difficulty': 'MEDIUM'
                })
            
            elif feature == 'cgpa' and value < 5.5:
                actions.append({
                    'action': f"Schedule emergency meeting with academic advisor within 48 hours. CGPA: {value:.2f}/10",
                    'priority': 'CRITICAL',
                    'deadline': 'Within 48 hours',
                    'expected_impact': 'Get personalized academic plan',
                    'difficulty': 'LOW'
                })
            
            elif feature == 'past_failures' and value > 0:
                actions.append({
                    'action': f"Meet department head to discuss remedial options for {int(value)} failed course(s)",
                    'priority': 'HIGH',
                    'deadline': 'This week',
                    'expected_impact': 'Clear path to course completion',
                    'difficulty': 'LOW'
                })
            
            elif feature == 'assignments_submitted' and value < 80:
                actions.append({
                    'action': f"Complete all pending assignments. Current rate: {value:.0f}%, aim for 100%",
                    'priority': 'HIGH',
                    'deadline': 'Next 5 days',
                    'expected_impact': 'Immediate grade improvement',
                    'difficulty': 'MEDIUM'
                })
            
            elif feature == 'study_hours_per_week' and value < 12:
                actions.append({
                    'action': f"Increase study time from {int(value)} to 15+ hours/week starting tomorrow",
                    'priority': 'HIGH',
                    'deadline': 'Start tomorrow',
                    'expected_impact': 'Better understanding and grades',
                    'difficulty': 'MEDIUM'
                })
        
        # Add category-specific actions
        if risk_category == 'CRITICAL':
            actions.insert(0, {
                'action': 'Contact student counseling services TODAY for support and guidance',
                'priority': 'CRITICAL',
                'deadline': 'Today',
                'expected_impact': 'Professional support and action plan',
                'difficulty': 'LOW'
            })
        
        return actions[:4]
    
    def _generate_short_term_goals(self, risk_factors: List[Dict], student_data: Dict) -> List[Dict]:
        """Generate short-term achievable goals"""
        
        goals = []
        
        # Attendance goal
        if student_data.get('attendance_rate', 100) < 85:
            current = student_data.get('attendance_rate', 0)
            goals.append({
                'goal': 'Achieve and maintain 85%+ attendance',
                'target_metric': '85% attendance for next 4 weeks',
                'action_steps': [
                    'Set daily alarms for all classes',
                    'Find accountability partner in class',
                    'Track attendance weekly'
                ],
                'success_indicator': 'Attend at least 17 out of 20 classes'
            })
        
        # CGPA goal
        if student_data.get('cgpa', 10) < 6.0:
            current = student_data.get('cgpa', 0)
            target = min(current + 1.0, 7.0)
            goals.append({
                'goal': f'Improve CGPA from {current:.2f} to {target:.2f}+',
                'target_metric': f'CGPA of {target:.2f} or higher by semester end',
                'action_steps': [
                    'Attend all tutoring sessions for weak subjects',
                    'Complete practice problems weekly',
                    'Form study group with high performers'
                ],
                'success_indicator': f'Semester CGPA above {target:.1f}'
            })
        
        # Assignment completion goal
        if student_data.get('assignments_submitted', 100) < 90:
            goals.append({
                'goal': 'Achieve 95%+ assignment completion rate',
                'target_metric': '19 out of 20 assignments submitted on time',
                'action_steps': [
                    'Use planner to track all deadlines',
                    'Start assignments 3 days before due date',
                    'Break large assignments into daily tasks'
                ],
                'success_indicator': 'No missed assignments for 4 weeks'
            })
        
        # Study hours goal
        if student_data.get('study_hours_per_week', 0) < 15:
            goals.append({
                'goal': 'Establish consistent 15+ hour weekly study routine',
                'target_metric': 'Minimum 15 hours/week for 6 weeks',
                'action_steps': [
                    'Block 2-3 hour study slots daily',
                    'Use library/quiet study space',
                    'Log study hours in tracking app'
                ],
                'success_indicator': 'Average 15+ hours over 6 weeks'
            })
        
        return goals[:4]
    
    def _generate_long_term_strategy(self, risk_category: str) -> List[Dict]:
        """Generate long-term strategies"""
        
        strategies = [
            {
                'strategy': 'Build sustainable study habits and time management skills',
                'rationale': 'Consistent habits are more effective than sporadic effort',
                'milestones': [
                    'Month 1: Establish daily routine',
                    'Month 2: Maintain 90% consistency',
                    'Month 3: Study habits become automatic'
                ]
            },
            {
                'strategy': 'Develop strong academic support network',
                'rationale': 'Success rarely happens in isolation - leverage available resources',
                'milestones': [
                    'Week 1: Identify mentors and study partners',
                    'Month 1: Regular engagement with support system',
                    'Ongoing: Maintain and expand network'
                ]
            },
            {
                'strategy': 'Focus on consistent attendance and active participation',
                'rationale': 'Physical presence and engagement directly correlate with success',
                'milestones': [
                    'Weekly: 100% attendance',
                    'Monthly: Active participation in discussions',
                    'Semester: Build strong faculty relationships'
                ]
            }
        ]
        
        return strategies
    
    def _generate_support_resources(self, risk_factors: List[Dict], 
                                   student_data: Dict) -> List[Dict]:
        """Generate relevant support resources"""
        
        resources = []
        
        # Academic support
        if student_data.get('cgpa', 10) < 6.0 or student_data.get('past_failures', 0) > 0:
            resources.append({
                'resource': 'Academic Tutoring Center',
                'purpose': 'Free one-on-one tutoring for struggling subjects',
                'action': 'Visit center or book online at tutoring.college.edu',
                'priority': 'HIGH'
            })
            resources.append({
                'resource': 'Department Faculty Office Hours',
                'purpose': 'Direct help from course instructors',
                'action': 'Check syllabus for office hours and attend weekly',
                'priority': 'HIGH'
            })
        
        # Counseling
        resources.append({
            'resource': 'Student Counseling Services',
            'purpose': 'Academic stress management and study strategies',
            'action': 'Call ext. 1234 or visit Student Center Room 201',
            'priority': 'MEDIUM'
        })
        
        # Financial support
        if student_data.get('family_income', float('inf')) < 50000:
            resources.append({
                'resource': 'Financial Aid Office',
                'purpose': 'Explore scholarship and assistance programs',
                'action': 'Visit Financial Aid Office with income documentation',
                'priority': 'HIGH'
            })
        
        # Time management
        resources.append({
            'resource': 'Academic Success Workshops',
            'purpose': 'Learn time management and study techniques',
            'action': 'Check workshop schedule on student portal',
            'priority': 'MEDIUM'
        })
        
        # Peer support
        resources.append({
            'resource': 'Study Groups and Peer Mentoring',
            'purpose': 'Learn from successful students',
            'action': 'Contact your department student association',
            'priority': 'MEDIUM'
        })
        
        return resources[:5]
    
    def _generate_study_plan(self, student_data: Dict) -> Dict:
        """Generate personalized study plan"""
        
        current_hours = student_data.get('study_hours_per_week', 0)
        target_hours = max(15, current_hours + 5)
        
        return {
            'weekly_schedule': f'{target_hours} hours/week: Mon-Fri (2-3 hrs/day), Weekend (4-5 hrs total)',
            'focus_areas': [
                'Courses with lowest grades or most difficult material',
                'Upcoming assignments and projects',
                'Review and practice problems'
            ],
            'techniques': [
                'Pomodoro Technique (25 min study, 5 min break)',
                'Active recall and self-testing',
                'Spaced repetition for memorization',
                'Practice problems before reviewing solutions'
            ]
        }
    
    def _generate_motivation_message(self, risk_score: int, risk_category: str,
                                    student_data: Dict) -> str:
        """Generate personalized motivation message"""
        
        cgpa = student_data.get('cgpa', 0)
        attendance = student_data.get('attendance_rate', 0)
        
        if risk_category == 'CRITICAL':
            message = (
                f"Your situation is challenging with a {risk_score}% risk score, but you still have control over your outcome. "
                f"Many students have turned around from similar positions by taking decisive action now. "
                f"The next 2-4 weeks are crucial - commit to the immediate actions recommended, reach out for support, "
                f"and remember that every small step forward counts. You're not alone in this journey."
            )
        elif risk_category == 'HIGH':
            message = (
                f"You're facing some serious academic challenges, but the path forward is clear. "
                f"With focused effort on your top risk areas - especially {'attendance' if attendance < 75 else 'CGPA improvement'} - "
                f"you can reduce your risk significantly within 4-6 weeks. "
                f"This is your wake-up call, not your final verdict. Take action today."
            )
        elif risk_category == 'MEDIUM':
            message = (
                f"You're at a crossroads where small changes can make a big difference. "
                f"Your {risk_score}% risk score means you're close to either improving or declining - you get to choose which direction. "
                f"Focus on consistency rather than perfection, and don't hesitate to ask for help when you need it. "
                f"You have the foundation to succeed."
            )
        else:
            message = (
                f"You're doing well with strong fundamentals in place. "
                f"Keep maintaining your good habits - consistency is key to long-term success. "
                f"Stay engaged, continue attending classes regularly, and don't become complacent. "
                f"You're on the right track!"
            )
        
        return message
    
    def _generate_outcome_scenarios(self, risk_score: int, risk_category: str) -> Dict:
        """Generate realistic outcome scenarios"""
        
        if risk_score >= 75:
            return {
                'if_no_action': 'Very high likelihood of dropout within 3-6 months. Academic standing will likely worsen, leading to probation or dismissal.',
                'if_minimal_effort': 'Risk may stabilize but remain high (60-70%). Some improvement in grades but fundamental issues persist. May need extra semester.',
                'if_full_commitment': 'Can reduce risk to 40-50% within 8-10 weeks with intensive intervention. Recovery possible but requires sustained effort through semester end.'
            }
        elif risk_score >= 50:
            return {
                'if_no_action': 'Risk will likely increase to 70-80% within 2-3 months. Academic difficulties will compound, making recovery harder.',
                'if_minimal_effort': 'Risk may decrease to 40-45%. Some improvement but inconsistent results. Will need continuous monitoring.',
                'if_full_commitment': 'Can reduce risk to 25-30% within 6-8 weeks. Good chance of achieving satisfactory standing by semester end with dedicated effort.'
            }
        elif risk_score >= 25:
            return {
                'if_no_action': 'Risk may gradually increase to 40-50%. Small issues can snowball if ignored over time.',
                'if_minimal_effort': 'Risk will likely stabilize at current level (25-35%). Manageable but not improving.',
                'if_full_commitment': 'Can reduce risk to under 20% within 4-6 weeks. Strong likelihood of achieving good academic standing.'
            }
        else:
            return {
                'if_no_action': 'Low risk may increase slightly to 15-25% if good habits are not maintained.',
                'if_minimal_effort': 'Risk will remain low (under 20%). Continue current positive trajectory.',
                'if_full_commitment': 'Risk can be reduced to under 10%. Potential for excellent academic outcomes and opportunities.'
            }
    
    def _generate_timeline(self, risk_score: int) -> Dict:
        """Generate improvement timeline"""
        
        if risk_score >= 75:
            return {
                'initial_changes': '7-10 days: First positive indicators (better attendance, assignment completion)',
                'measurable_progress': '4-6 weeks: Noticeable improvement in grades and engagement metrics',
                'full_recovery': '10-14 weeks: Risk level drops to MEDIUM or lower with sustained effort'
            }
        elif risk_score >= 50:
            return {
                'initial_changes': '5-7 days: Quick wins from immediate actions become visible',
                'measurable_progress': '3-4 weeks: Significant improvement in key risk factors',
                'full_recovery': '6-10 weeks: Risk level reduces to LOW with consistent effort'
            }
        elif risk_score >= 25:
            return {
                'initial_changes': '3-5 days: Immediate improvement from corrective actions',
                'measurable_progress': '2-3 weeks: Clear positive trend in performance metrics',
                'full_recovery': '4-6 weeks: Risk level drops to minimal with maintained habits'
            }
        else:
            return {
                'initial_changes': 'Already performing well - maintain current trajectory',
                'measurable_progress': 'Ongoing - continue monitoring key metrics weekly',
                'full_recovery': 'Currently in good standing - focus on consistency'
            }
    
    def _calculate_success_probability(self, risk_score: int, student_data: Dict) -> Dict:
        """Calculate success probability with recommended actions"""
        
        # Base probability (inverse of risk)
        base_probability = 100 - risk_score
        
        # Adjust based on positive factors
        adjustments = 0
        
        if student_data.get('scholarship') == 1:
            adjustments += 5  # Scholarship recipients tend to be more motivated
        
        if student_data.get('parental_education') in ['GRADUATE', 'POSTGRADUATE']:
            adjustments += 5  # Family support and expectations
        
        if student_data.get('extra_curricular') == 1:
            adjustments += 3  # Engagement indicator
        
        if student_data.get('study_hours_per_week', 0) >= 15:
            adjustments += 7  # Already putting in effort
        
        # Calculate final probability
        success_prob = min(base_probability + adjustments, 95)  # Cap at 95%
        
        # Key success factors
        success_factors = []
        
        if student_data.get('attendance_rate', 0) < 75:
            success_factors.append('Consistent attendance (most critical)')
        if student_data.get('cgpa', 0) < 5.5:
            success_factors.append('Academic support and tutoring')
        if student_data.get('study_hours_per_week', 0) < 12:
            success_factors.append('Increased study time and better time management')
        
        # Add universal factors
        success_factors.extend([
            'Taking immediate action on recommendations',
            'Regular engagement with support resources',
            'Sustained effort over 6-8 weeks minimum'
        ])
        
        return {
            'with_recommended_actions': f'{success_prob}%',
            'key_success_factors': success_factors[:5]
        }


# ============================================================================
# Global instance and convenience function
# ============================================================================

# Create global advisor instance
_advisor_instance = None

def get_advisor() -> GeminiAdvisor:
    """Get or create global advisor instance"""
    global _advisor_instance
    if _advisor_instance is None:
        _advisor_instance = GeminiAdvisor()
    return _advisor_instance


def generate_personalized_advice(student_data: Dict, risk_factors: List[Dict],
                                 risk_score: int, risk_category: str) -> Dict:
    """
    Main function to generate personalized advice
    
    Args:
        student_data: Student profile data
        risk_factors: List of identified risk factors
        risk_score: Dropout risk score (0-100)
        risk_category: Risk category (LOW, MEDIUM, HIGH, CRITICAL)
        
    Returns:
        Dictionary with personalized advice and recommendations
    """
    advisor = get_advisor()
    return advisor.generate_advice(student_data, risk_factors, risk_score, risk_category)


# ============================================================================
# Testing and validation
# ============================================================================

def test_advisor():
    """Test the advisor with sample data"""
    
    print("="*80)
    print("TESTING GEMINI ADVISOR")
    print("="*80)
    
    # Sample student data
    sample_student = {
        'student_id': 'TEST123',
        'age': 20,
        'gender': 'Male',
        'department': 'CS',
        'cgpa': 4.5,
        'attendance_rate': 65,
        'past_failures': 3,
        'study_hours_per_week': 8,
        'assignments_submitted': 55,
        'projects_completed': 1,
        'total_activities': 2,
        'scholarship': 0,
        'extra_curricular': 0,
        'sports_participation': 0,
        'parental_education': 'Secondary',
        'family_income': 35000
    }
    
    sample_risk_factors = [
        {
            'feature_name': 'attendance_rate',
            'feature_value': 65,
            'impact_score': 85.5,
            'is_risk': True,
            'status': 'AT_RISK',
            'description': 'Attendance Rate: 65.0 (Below recommended 75.0)'
        },
        {
            'feature_name': 'cgpa',
            'feature_value': 4.5,
            'impact_score': 78.2,
            'is_risk': True,
            'status': 'AT_RISK',
            'description': 'CGPA: 4.50 (Below recommended 5.00)'
        },
        {
            'feature_name': 'past_failures',
            'feature_value': 3,
            'impact_score': 72.1,
            'is_risk': True,
            'status': 'AT_RISK',
            'description': 'Past Failures: 3 (Above recommended 2)'
        }
    ]
    
    # Generate advice
    advice = generate_personalized_advice(
        sample_student,
        sample_risk_factors,
        risk_score=72,
        risk_category='HIGH'
    )
    
    # Print results
    print("\n" + "="*80)
    print("GENERATED ADVICE")
    print("="*80)
    print(json.dumps(advice, indent=2))
    print("="*80)
    
    return advice


if __name__ == "__main__":
    # Run test
    test_advisor()