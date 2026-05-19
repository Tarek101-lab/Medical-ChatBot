"""
Intent Classifier - FIXED: Better validation
"""

import re


class IntentClassifier:
    def __init__(self):
        # Valid symptom patterns - must match these to be a symptom report
        self.valid_symptom_patterns = [
            r'my\s+(throat|head|stomach|chest|back|arm|leg|neck)\s+(hurts|aches|is\s+sore)',
            r'i\s+have\s+(a|an)?\s*(sore\s+throat|headache|fever|cough|rash)',
            r'i\s+feel\s+(nauseous|dizzy|tired|fatigued)',
            r'sore\s+throat',
            r'runny\s+nose',
            r'stuffy\s+nose',
            r'chest\s+pain',
            r'stomach\s+pain',
            r'headache',
            r'fever',
            r'cough',
            r'nausea',
            r'vomiting',
            r'diarrhea',
            r'fatigue',
            r'dizziness',
            r'rash',
        ]
        
        # Valid answers
        self.valid_yes = {'yes', 'yeah', 'yep', 'yup', 'sure', 'correct', 'right'}
        self.valid_no = {'no', 'nope', 'nah', 'not', 'never'}
        
        # Duration pattern
        self.duration_pattern = r'(\d+)\s*(day|days|hour|hours|week|weeks|month|months)'
        
        # Severity pattern
        self.severity_pattern = r'(\d{1,2})\s*/?\s*10?'
        self.severity_words = {'mild', 'moderate', 'severe', 'unbearable', 'terrible'}
    
    def classify(self, text: str, context: str = None) -> str:
        """Classify user intent"""
        if not text:
            return "unknown"
        
        t = text.lower().strip()
        
        # Check commands
        if t in ['help', 'reset', 'quit', 'exit', 'bye', 'status']:
            return "command"
        
        # Check yes/no (exact matches only)
        if t in self.valid_yes:
            return "answer_yes"
        if t in self.valid_no:
            return "answer_no"
        
        # Check duration
        if re.search(self.duration_pattern, t):
            return "answer_duration"
        
        # Check severity
        if re.search(self.severity_pattern, t):
            return "answer_severity"
        if any(word in t for word in self.severity_words):
            return "answer_severity"
        
        # Check if it's a symptom report
        for pattern in self.valid_symptom_patterns:
            if re.search(pattern, t, re.IGNORECASE):
                return "report_symptom"
        
        # Check for simple symptom words (but only if they're not random)
        symptom_words = ['fever', 'cough', 'nausea', 'rash', 'headache']
        if any(word in t for word in symptom_words):
            # Make sure it's not a false positive like "gay" or "die"
            if len(t) > 2 and t not in ['gay', 'die', 'dead', 'wtf', 'wtf?']:
                return "report_symptom"
        
        # If we have context from previous question, assume it's an answer
        if context:
            return f"answer_{context}"
        
        return "unknown"