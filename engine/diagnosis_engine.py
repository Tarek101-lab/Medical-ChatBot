"""
Diagnosis Engine - FIXED: Correct condition matching
"""

from typing import Dict, List


class DiagnosisEngine:
    def __init__(self):
        # Direct condition mapping based on symptoms
        self.condition_map = {
            'sore throat': ['Strep Throat', 'Common Cold', 'Influenza'],
            'fever': ['Influenza', 'Strep Throat', 'Common Cold'],
            'cough': ['Common Cold', 'Influenza', 'Bronchitis'],
            'runny nose': ['Common Cold', 'Allergies', 'Influenza'],
            'headache': ['Tension Headache', 'Migraine', 'Influenza'],
            'nausea': ['Gastroenteritis', 'Migraine', 'Indigestion'],
            'fatigue': ['Influenza', 'Common Cold', 'Fatigue'],
            'body aches': ['Influenza', 'Common Cold'],
            'difficulty swallowing': ['Strep Throat', 'Common Cold'],
        }
        
        self.condition_details = {
            'Common Cold': {
                'advice': 'Rest, stay hydrated, use over-the-counter cold medicine. Symptoms should improve in 3-7 days.',
                'when_to_see': 'If symptoms last more than 10 days, fever above 101°F, or severe sinus pain.'
            },
            'Strep Throat': {
                'advice': 'See a doctor for a strep test. Strep throat requires antibiotics to prevent complications.',
                'when_to_see': 'See a doctor within 24-48 hours for testing and antibiotics.'
            },
            'Influenza': {
                'advice': 'Rest, hydrate, take fever reducers. Antiviral medications may help if started early.',
                'when_to_see': 'If fever persists over 3 days, difficulty breathing, or symptoms worsen.'
            },
            'Allergies': {
                'advice': 'Use antihistamines, nasal sprays, and avoid allergens. Consider allergy testing if persistent.',
                'when_to_see': 'If over-the-counter medications don\'t help or symptoms interfere with daily life.'
            },
            'Tension Headache': {
                'advice': 'Rest in a dark room, apply cold compress, take OTC pain relievers like ibuprofen or acetaminophen.',
                'when_to_see': 'If headaches occur frequently (more than 15 days per month) or worsen.'
            },
            'Migraine': {
                'advice': 'Rest in a dark, quiet room. Apply cold compress. Consider migraine-specific medications.',
                'when_to_see': 'If migraines are frequent, severe, or don\'t respond to OTC medications.'
            },
            'Gastroenteritis': {
                'advice': 'Stay hydrated with water, clear broths, or electrolyte solutions. Rest and eat bland foods (BRAT diet).',
                'when_to_see': 'If unable to keep fluids down for 24 hours, bloody diarrhea, fever over 102°F.'
            },
            'Indigestion': {
                'advice': 'Eat smaller meals, avoid spicy/fatty foods, try antacids.',
                'when_to_see': 'If persistent, with weight loss, black stools, or severe pain.'
            }
        }
    
    def diagnose(self, session_data: Dict) -> Dict:
        """Diagnose based on symptoms"""
        symptoms = session_data.get('symptoms', [])
        answers = session_data.get('answers', {})
        
        if not symptoms:
            return {
                'diagnosis': 'Unknown',
                'confidence': 0,
                'advice': 'Please describe your symptoms for a proper assessment.',
                'when_to_see_doctor': 'Consult a doctor if symptoms persist.'
            }
        
        # Score each possible condition
        scores = {}
        
        for symptom in symptoms:
            symptom_lower = symptom.lower()
            if symptom_lower in self.condition_map:
                for condition in self.condition_map[symptom_lower]:
                    scores[condition] = scores.get(condition, 0) + 1
        
        # Check for fever (important discriminator)
        has_fever = answers.get('fever', False)
        if has_fever:
            if 'Influenza' in scores:
                scores['Influenza'] += 2
            if 'Strep Throat' in scores:
                scores['Strep Throat'] += 1
        
        # Check duration
        duration = answers.get('duration', '')
        import re
        days_match = re.search(r'(\d+)', str(duration))
        if days_match:
            days = int(days_match.group(1))
            if days <= 3:
                # Acute conditions
                if 'Common Cold' in scores:
                    scores['Common Cold'] += 1
            elif days >= 7:
                # Allergies last longer
                if 'Allergies' in scores:
                    scores['Allergies'] += 1
        
        if not scores:
            # Default fallback
            return {
                'diagnosis': 'Likely Viral Infection',
                'confidence': 40,
                'advice': 'Rest, stay hydrated, monitor symptoms. Most viral infections resolve within 5-7 days.',
                'when_to_see_doctor': 'If symptoms worsen or persist beyond 7 days, consult a doctor.',
                'alternative_diagnoses': ['Common Cold', 'Influenza']
            }
        
        # Get best match
        best_condition = max(scores, key=scores.get)
        max_score = scores[best_condition]
        
        # Calculate confidence
        confidence = min(85, 40 + (max_score * 15))
        
        details = self.condition_details.get(best_condition, {
            'advice': 'Consult a healthcare provider for proper diagnosis.',
            'when_to_see': 'If symptoms persist or worsen, see a doctor.'
        })
        
        # Get alternatives
        alternatives = [c for c, s in sorted(scores.items(), key=lambda x: x[1], reverse=True)[1:3] if s >= 1]
        
        return {
            'diagnosis': best_condition,
            'confidence': confidence,
            'advice': details['advice'],
            'when_to_see_doctor': details['when_to_see'],
            'alternative_diagnoses': alternatives
        }