"""
Response Generator for Medical Analyzer Chatbot
Generates natural-sounding responses using template-based generation
"""

import random
from typing import Dict, List, Optional

class ResponseGenerator:
    def __init__(self):
        """Initialize response templates"""
        
        # Main diagnosis templates
        self.diagnosis_templates = [
            "Based on what you've described, you may be experiencing {condition}. {advice}",
            "Your symptoms — {symptoms} — are commonly associated with {condition}. {advice}",
            "It sounds like this could be {condition}. {advice}",
            "According to your symptoms ({symptoms}), you might have {condition}. {advice}",
            "The pattern of symptoms you described suggests {condition}. {advice}",
            "After reviewing your information, it appears you may have {condition}. {advice}",
            "{condition} is a possibility given your symptoms: {symptoms}. {advice}",
            "I've analyzed your symptoms and they point toward {condition}. {advice}"
        ]
        
        # High confidence templates (when confidence > 80%)
        self.high_confidence_templates = [
            "Based on what you've described, you likely have {condition}. {advice}",
            "Your symptoms strongly suggest {condition}. {advice}",
            "This appears to be a classic case of {condition}. {advice}"
        ]
        
        # Low confidence templates (when confidence < 50%)
        self.low_confidence_templates = [
            "It's difficult to be certain, but this could be {condition}. {advice}",
            "Your symptoms are somewhat consistent with {condition}, but {advice}",
            "One possibility to consider is {condition}. {advice}"
        ]
        
        # No diagnosis template
        self.no_diagnosis_template = (
            "I'm having trouble identifying a specific condition based on what you've told me. "
            "{advice} If your symptoms persist or worsen, please consult a healthcare provider."
        )
        
        # Clarification templates (when more info needed)
        self.clarification_templates = [
            "Could you tell me more about your {symptom}?",
            "I need a bit more information. Can you describe your {symptom} in more detail?",
            "To help me better understand, please tell me more about your {symptom}."
        ]
        
        # Follow-up question templates
        self.follow_up_templates = {
            "duration": [
                "How long have you been experiencing this?",
                "When did these symptoms start?",
                "How many days have you had this?"
            ],
            "severity": [
                "On a scale of 1-10, how severe is the pain/discomfort?",
                "Would you say this is mild, moderate, or severe?",
                "How much is this affecting your daily activities?"
            ],
            "fever": [
                "Do you have a fever?",
                "Have you checked your temperature recently?",
                "Are you experiencing any fever or chills?"
            ],
            "location": [
                "Where exactly is the pain located?",
                "Can you point to where you feel the discomfort?",
                "Is the pain in one specific area or all over?"
            ],
            "general": [
                "Could you describe your symptoms in more detail?",
                "What other symptoms are you experiencing?",
                "Is there anything that makes it better or worse?"
            ]
        }
        
        # Symptom confirmation templates
        self.confirmation_templates = [
            "I see. You're experiencing {symptom}.",
            "Thanks for telling me about the {symptom}.",
            "Got it - you have {symptom}.",
            "Thank you. That helps me understand better."
        ]
        
        # Closing sentences
        self.closings = [
            "Feel better soon!",
            "Take care of yourself.",
            "I hope you feel better soon.",
            "Wishing you a speedy recovery.",
            "Remember to rest and stay hydrated."
        ]
        
        # Additional advice templates for common conditions
        self.condition_advice = {
            "common_cold": "Rest, drink plenty of fluids, and consider over-the-counter cold medicine.",
            "strep_throat": "See a doctor for a strep test - you may need antibiotics.",
            "influenza": "Rest, stay hydrated, and take fever reducers if needed.",
            "allergies": "Try over-the-counter antihistamines and avoid known allergens.",
            "tension_headache": "Rest, apply a cold compress, and try OTC pain relievers.",
            "migraine": "Rest in a dark, quiet room. Apply cold compress to your head.",
            "indigestion": "Avoid spicy/fatty foods, eat smaller meals, and try antacids.",
            "gastroenteritis": "Stay hydrated with water or electrolyte solutions. Eat bland foods.",
            "muscle_strain": "Rest the area, apply ice, and take anti-inflammatory medication.",
            "contact_dermatitis": "Apply hydrocortisone cream and avoid the irritant."
        }
        
        # Disclaimer (appended to EVERY response)
        self.disclaimer = (
            "\n\n---\n"
            "⚠️ **Disclaimer**: This is not a medical diagnosis. "
            "This information is for educational purposes only. "
            "Always consult a qualified healthcare professional for proper medical advice."
        )
        
        # Emergency disclaimer (stronger version)
        self.emergency_disclaimer = (
            "\n\n---\n"
            "🚨 **EMERGENCY DISCLAIMER**: If you are experiencing a medical emergency "
            "(severe bleeding, difficulty breathing, chest pain, loss of consciousness), "
            "please call your local emergency number immediately."
        )
    
    def generate_greeting(self) -> str:
        """Generate a friendly greeting response"""
        greetings = [
            "Hello! I'm your medical assistant. Please describe your symptoms.",
            "Hi there! Tell me what symptoms you're experiencing, and I'll try to help.",
            "Welcome! How can I assist you with your health concerns today?",
            "Hello! Please share your symptoms, and I'll provide some guidance."
        ]
        return random.choice(greetings) + self.disclaimer
    
    def generate_confirmation(self, symptom: str) -> str:
        """Generate a confirmation response after hearing a symptom"""
        template = random.choice(self.confirmation_templates)
        return template.format(symptom=symptom)
    
    def generate_follow_up(self, question_type: str = "general") -> str:
        """Generate a follow-up question"""
        templates = self.follow_up_templates.get(question_type, self.follow_up_templates["general"])
        return random.choice(templates)
    
    def generate_clarification(self, symptom: str = None) -> str:
        """Generate a clarification request"""
        if symptom:
            template = random.choice(self.clarification_templates)
            return template.format(symptom=symptom)
        return "Could you please provide more details about your symptoms?"
    
    def generate_diagnosis_response(self, diagnosis_result: Dict, session_summary: Dict = None) -> str:
        """
        Generate a complete diagnosis response based on the diagnosis engine results
        
        Args:
            diagnosis_result: Output from diagnosis_engine.diagnose()
            session_summary: Optional session summary with symptoms list
        
        Returns:
            Natural language diagnosis response with disclaimer
        """
        diagnosis = diagnosis_result.get("diagnosis", "Unknown")
        confidence = diagnosis_result.get("confidence", 0)
        advice = diagnosis_result.get("advice", "Rest and consult a doctor if symptoms persist.")
        alternatives = diagnosis_result.get("alternative_diagnoses", [])
        
        # Get symptoms from session or diagnosis result
        symptoms = []
        if session_summary:
            symptoms = session_summary.get("symptoms", [])
        
        # Format symptoms list for display
        symptoms_text = self._format_symptoms(symptoms)
        
        # Choose appropriate template based on confidence
        if diagnosis == "Uncertain" or confidence < 30:
            response = self.no_diagnosis_template.format(advice=advice)
        else:
            # Pick template based on confidence
            if confidence >= 80:
                templates = self.high_confidence_templates
            elif confidence <= 50:
                templates = self.low_confidence_templates
            else:
                templates = self.diagnosis_templates
            
            template = random.choice(templates)
            
            response = template.format(
                condition=diagnosis,
                symptoms=symptoms_text if symptoms_text else "what you've described",
                advice=advice
            )
        
        # Add alternative possibilities if confidence is medium
        if 40 <= confidence < 80 and alternatives:
            alt_list = ", ".join(alternatives[:2])
            response += f"\n\nOther possibilities include: {alt_list}."
        
        # Add closing sentence
        response += f"\n\n{random.choice(self.closings)}"
        
        # Add disclaimer
        response += self.disclaimer
        
        return response
    
    def generate_emergency_response(self, danger_reason: str = None) -> str:
        """
        Generate emergency response when danger detected
        """
        emergency_msg = (
            "🚨 **MEDICAL EMERGENCY DETECTED** 🚨\n\n"
            "The symptoms you described require immediate medical attention.\n\n"
            "**Please take action now:**\n"
            "• Call your local emergency number (140 lebanese red cross number)\n"
            "• Go to the nearest emergency hospital immediately\n"
            "• Do NOT drive yourself - call for an ambulance if needed\n"
        )
        
        if danger_reason:
            emergency_msg += f"\nReason: {danger_reason}\n"
        
        emergency_msg += self.emergency_disclaimer
        
        return emergency_msg
    
    def generate_transition(self) -> str:
        """Generate a transition message before asking follow-up questions"""
        transitions = [
            "Let me ask you a few more questions to better understand.",
            "To give you a better assessment, I need some additional information.",
            "Thanks for sharing that. A few follow-up questions:",
            "I see. Let me gather a bit more information."
        ]
        return random.choice(transitions)
    
    def generate_end_conversation(self) -> str:
        """Generate end of conversation message"""
        endings = [
            "Thank you for using the Medical Assistant. Take care!",
            "I hope this was helpful. Feel better soon!",
            "Remember, I'm here if you need to discuss more symptoms later. Goodbye!",
            "Stay healthy! Come back if you have more questions."
        ]
        return random.choice(endings) + self.disclaimer
    
    def _format_symptoms(self, symptoms: List[str]) -> str:
        """Format symptom list for natural language"""
        if not symptoms:
            return ""
        
        # Clean and deduplicate symptoms
        unique_symptoms = []
        for s in symptoms:
            # Handle common variations
            clean_s = s.replace("pain", "").strip()
            if clean_s and clean_s not in unique_symptoms:
                unique_symptoms.append(clean_s if clean_s else s)
            elif s not in unique_symptoms:
                unique_symptoms.append(s)
        
        if len(unique_symptoms) == 1:
            return unique_symptoms[0]
        elif len(unique_symptoms) == 2:
            return f"{unique_symptoms[0]} and {unique_symptoms[1]}"
        else:
            return ", ".join(unique_symptoms[:-1]) + f", and {unique_symptoms[-1]}"
    
    def generate_no_symptom_response(self) -> str:
        """Response when user hasn't provided symptoms yet"""
        return "I notice you haven't described any specific symptoms yet. Could you please tell me what you're experiencing?" + self.disclaimer
    
    def generate_help_response(self) -> str:
        """Response for help intent"""
        return (
            "I can help you analyze common symptoms like sore throat, headache, "
            "stomach issues, rashes, and more. Simply describe what you're feeling, "
            "and I'll ask follow-up questions to better understand.\n\n"
            "**Important**: For medical emergencies (chest pain, difficulty breathing, "
            "severe bleeding), please call emergency services immediately."
        ) + self.disclaimer


# ============ TEST THE RESPONSE GENERATOR ============

if __name__ == "__main__":
    rg = ResponseGenerator()
    
    print("=" * 80)
    print("RESPONSE GENERATOR TEST")
    print("=" * 80)
    
    # Test 1: Greeting
    print("\n📋 TEST 1: Greeting")
    print("-" * 40)
    print(rg.generate_greeting())
    
    # Test 2: Symptom confirmation
    print("\n📋 TEST 2: Symptom Confirmation")
    print("-" * 40)
    print(rg.generate_confirmation("sore throat"))
    
    # Test 3: Follow-up questions
    print("\n📋 TEST 3: Follow-up Questions")
    print("-" * 40)
    print(f"Duration: {rg.generate_follow_up('duration')}")
    print(f"Severity: {rg.generate_follow_up('severity')}")
    print(f"Fever: {rg.generate_follow_up('fever')}")
    
    # Test 4: High confidence diagnosis
    print("\n📋 TEST 4: High Confidence Diagnosis")
    print("-" * 40)
    diagnosis_result_high = {
        "diagnosis": "Common Cold",
        "confidence": 85,
        "advice": "Rest, stay hydrated, use over-the-counter cold medicine.",
        "alternative_diagnoses": ["Seasonal Allergies"]
    }
    session_with_symptoms = {
        "symptoms": ["runny nose", "sore throat", "cough"]
    }
    print(rg.generate_diagnosis_response(diagnosis_result_high, session_with_symptoms))
    
    # Test 5: Medium confidence diagnosis
    print("\n📋 TEST 5: Medium Confidence Diagnosis")
    print("-" * 40)
    diagnosis_result_med = {
        "diagnosis": "Tension Headache",
        "confidence": 65,
        "advice": "Rest, apply cold compress, take OTC pain relievers.",
        "alternative_diagnoses": ["Migraine", "Sinus Headache"]
    }
    session_with_symptoms2 = {
        "symptoms": ["headache", "pressure", "neck pain"]
    }
    print(rg.generate_diagnosis_response(diagnosis_result_med, session_with_symptoms2))
    
    # Test 6: Low confidence / Uncertain diagnosis
    print("\n📋 TEST 6: Low Confidence Diagnosis")
    print("-" * 40)
    diagnosis_result_low = {
        "diagnosis": "Uncertain",
        "confidence": 20,
        "advice": "Your symptoms are mild and could resolve on their own.",
        "alternative_diagnoses": []
    }
    print(rg.generate_diagnosis_response(diagnosis_result_low))
    
    # Test 7: Emergency response
    print("\n📋 TEST 7: Emergency Response")
    print("-" * 40)
    print(rg.generate_emergency_response("Chest pain detected"))
    
    # Test 8: Transition message
    print("\n📋 TEST 8: Transition Message")
    print("-" * 40)
    print(rg.generate_transition())
    
    # Test 9: Help response
    print("\n📋 TEST 9: Help Response")
    print("-" * 40)
    print(rg.generate_help_response())
    
    # Test 10: Different template variations
    print("\n📋 TEST 10: Template Variations (Multiple Runs)")
    print("-" * 40)
    for i in range(5):
        response = rg.generate_diagnosis_response(diagnosis_result_high, session_with_symptoms)
        # Extract just the first line to show variation
        first_line = response.split('\n')[0]
        print(f"  {i+1}. {first_line}...")
    
    print("\n" + "=" * 80)
    print("RESPONSE GENERATOR READY FOR INTEGRATION")
    print("=" * 80)