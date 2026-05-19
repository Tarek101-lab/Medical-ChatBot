"""
Danger Detector - Fixed version
"""

class DangerDetector:
    def __init__(self):
        # CRITICAL emergencies - ALWAYS trigger
        self.critical_keywords = [
            "chest pain", "heart attack", "cardiac arrest",
            "can't breathe", "cannot breathe", "not breathing",
            "stroke", "severe bleeding", "unconscious", "passed out",
            "seizure", "anaphylaxis", "choking"
        ]
        
        # Medical body parts
        self.medical_body_parts = {
            "leg", "arm", "head", "bone", "rib", "wrist", "ankle", 
            "hip", "shoulder", "neck", "back", "finger", "toe", 
            "hand", "foot", "nose", "jaw", "spine", "skull", "chest"
        }
        
        # Objects (non-medical)
        self.objects = {
            "phone", "computer", "laptop", "screen", "tv", "tablet",
            "charger", "remote", "keyboard", "mouse", "printer"
        }
    
    def is_dangerous(self, user_input: str) -> dict:
        if not user_input:
            return {'dangerous': False, 'reason': None}
        
        text = user_input.lower()
        
        # Check critical keywords first
        for keyword in self.critical_keywords:
            if keyword in text:
                return {'dangerous': True, 'reason': keyword}
        
        # Check "broke" - distinguish between body part and object
        if "broke" in text or "broken" in text:
            has_body_part = any(part in text for part in self.medical_body_parts)
            has_object = any(obj in text for obj in self.objects)
            
            if has_body_part:
                return {'dangerous': True, 'reason': f"Possible broken {text}"}
            elif has_object:
                # Clearly a broken object, NOT an emergency
                return {'dangerous': False, 'reason': None}
            else:
                # Ambiguous - ask for clarification
                return {
                    'dangerous': False, 
                    'severity': 'needs_clarification',
                    'clarify_question': "Did you break a bone or injure yourself, or are you describing a broken object?"
                }
        
        # Check "bleeding"
        if "bleeding" in text or "bleed" in text:
            has_body_part = any(part in text for part in self.medical_body_parts)
            has_object = any(obj in text for obj in self.objects)
            
            if has_body_part:
                return {'dangerous': True, 'reason': f"Bleeding: {text}"}
            elif has_object:
                return {'dangerous': False, 'reason': None}
            else:
                return {
                    'dangerous': False,
                    'severity': 'needs_clarification',
                    'clarify_question': "Are you bleeding (medical emergency) or describing something else?"
                }
        
        return {'dangerous': False, 'reason': None}