"""
Entity Extractor - FIXED: Proper symptom recognition
"""

import re
from typing import List, Dict


class EntityExtractor:
    def __init__(self):
        # Body parts
        self.body_parts = {
            'head', 'throat', 'chest', 'stomach', 'back', 'arm', 'leg',
            'knee', 'shoulder', 'neck', 'jaw', 'ear', 'eye', 'nose',
            'wrist', 'ankle', 'hip', 'elbow', 'finger', 'toe',
            'muscle', 'joint', 'skin', 'foot', 'hand'
        }
        
        # Symptom mapping - PRIORITIZE multi-word symptoms FIRST
        self.symptom_map = [
            # Multi-word symptoms (check these first)
            ('sore throat', 'sore throat'),
            ('runny nose', 'runny nose'),
            ('stuffy nose', 'stuffy nose'),
            ('chest pain', 'chest pain'),
            ('stomach pain', 'stomach pain'),
            ('muscle pain', 'muscle pain'),
            ('difficulty swallowing', 'difficulty swallowing'),
            ('light sensitivity', 'light sensitivity'),
            ('shortness of breath', 'shortness of breath'),
            ('body aches', 'body aches'),
            ('throbbing headache', 'throbbing headache'),
            
            # Single word symptoms
            ('headache', 'headache'),
            ('cough', 'cough'),
            ('fever', 'fever'),
            ('nausea', 'nausea'),
            ('vomiting', 'vomiting'),
            ('diarrhea', 'diarrhea'),
            ('fatigue', 'fatigue'),
            ('dizziness', 'dizziness'),
            ('rash', 'rash'),
            ('itching', 'itching'),
            ('bloating', 'bloating'),
            ('gas', 'gas'),
            ('hurt', 'pain'),
            ('hurts', 'pain'),
            ('aching', 'pain'),
            ('sore', 'soreness'),
        ]
        
        # Negation words
        self.negation_words = {'no', 'not', 'never', 'without', 'none', "don't", "doesn't", "didn't"}
        
        # Severity
        self.severity_map = {
            'mild': 'mild', 'slight': 'mild', 'minor': 'mild',
            'moderate': 'moderate',
            'severe': 'severe', 'intense': 'severe', 'extreme': 'severe',
            'unbearable': 'severe', 'terrible': 'severe'
        }
        
        # Duration patterns
        self.duration_patterns = [
            (r'(\d+)\s+days?', 'days'),
            (r'(\d+)\s+hours?', 'hours'),
            (r'(\d+)\s+weeks?', 'weeks'),
            (r'since\s+(yesterday|today)', 'reference'),
            (r'(\d+)\s+days?\s+ago', 'ago')
        ]
    
    def extract_symptoms(self, text: str) -> List[Dict]:
        """Extract symptoms - check multi-word first"""
        text_lower = text.lower()
        found = []
        seen = set()
        
        # First, check for multi-word symptoms (priority)
        for symptom_phrase, symptom_name in self.symptom_map:
            if ' ' in symptom_phrase:  # Multi-word
                if symptom_phrase in text_lower:
                    if symptom_name not in seen:
                        # Check if negated
                        negated = self._is_negated(text_lower, symptom_phrase)
                        found.append({
                            'entity': 'symptom',
                            'value': symptom_name,
                            'negated': negated
                        })
                        seen.add(symptom_name)
        
        # Then check single words
        for symptom_word, symptom_name in self.symptom_map:
            if ' ' not in symptom_word:  # Single word
                pattern = r'\b' + re.escape(symptom_word) + r'\b'
                if re.search(pattern, text_lower):
                    if symptom_name not in seen:
                        negated = self._is_negated(text_lower, symptom_word)
                        found.append({
                            'entity': 'symptom',
                            'value': symptom_name,
                            'negated': negated
                        })
                        seen.add(symptom_name)
        
        return found
    
    def extract_body_parts(self, text: str) -> List[Dict]:
        """Extract body parts from text"""
        text_lower = text.lower()
        found = []
        seen = set()
        
        for part in self.body_parts:
            pattern = r'\b' + re.escape(part) + r'\b'
            if re.search(pattern, text_lower):
                if part not in seen:
                    found.append({'entity': 'body_part', 'value': part})
                    seen.add(part)
        
        return found
    
    def extract_severity(self, text: str) -> List[Dict]:
        """Extract severity from text"""
        text_lower = text.lower()
        found = []
        
        for word, level in self.severity_map.items():
            if word in text_lower:
                found.append({'entity': 'severity', 'value': word, 'level': level})
                break  # Only take first severity
        
        # Extract number ratings (1-10)
        match = re.search(r'(\d+)\s*/?\s*10?', text_lower)
        if match:
            num = int(match.group(1))
            if 1 <= num <= 10:
                found.append({'entity': 'severity', 'value': f"{num}/10", 'level': 'numeric'})
        
        return found
    
    def extract_duration(self, text: str) -> List[Dict]:
        """Extract duration from text"""
        text_lower = text.lower()
        found = []
        
        for pattern, dur_type in self.duration_patterns:
            match = re.search(pattern, text_lower)
            if match:
                found.append({'entity': 'duration', 'value': match.group(0), 'type': dur_type})
                break
        
        return found
    
    def _is_negated(self, text: str, symptom: str, window: int = 10) -> bool:
        """Check if symptom is negated"""
        # Find position of symptom
        pos = text.find(symptom)
        if pos == -1:
            return False
        
        # Look at text before the symptom
        before_text = text[max(0, pos - window):pos]
        for neg in self.negation_words:
            if neg in before_text.split():
                return True
        
        return False
    
    def _tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        text = re.sub(r'[^\w\s\']', ' ', text.lower())
        return text.split()
    
    def extract_all(self, text: str) -> Dict:
        """Extract all entities from text"""
        if not text:
            return {'body_parts': [], 'symptoms': [], 'severity': [], 'durations': [], 'summary': ''}
        
        body_parts = self.extract_body_parts(text)
        symptoms = self.extract_symptoms(text)
        severity = self.extract_severity(text)
        durations = self.extract_duration(text)
        
        # Build summary
        summary_parts = []
        
        pos_symptoms = [s['value'] for s in symptoms if not s.get('negated', False)]
        if pos_symptoms:
            summary_parts.append(f"symptoms: {', '.join(pos_symptoms)}")
        
        if body_parts:
            summary_parts.append(f"location: {', '.join([b['value'] for b in body_parts])}")
        
        if severity:
            summary_parts.append(f"severity: {severity[0]['value']}")
        
        if durations:
            summary_parts.append(f"duration: {durations[0]['value']}")
        
        return {
            'body_parts': body_parts,
            'symptoms': symptoms,
            'severity': severity,
            'durations': durations,
            'summary': '; '.join(summary_parts) if summary_parts else 'No entities extracted'
        }


if __name__ == "__main__":
    extractor = EntityExtractor()
    
    test_inputs = [
        "I have a sore throat",
        "My head hurts for 3 days",
        "I have a sore throat and fever",
        "My phone broke",
    ]
    
    for test in test_inputs:
        print(f"\nInput: {test}")
        result = extractor.extract_all(test)
        print(f"Symptoms: {[s['value'] for s in result['symptoms'] if not s.get('negated')]}")
        print(f"Summary: {result['summary']}")