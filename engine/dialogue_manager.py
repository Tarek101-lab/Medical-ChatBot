"""
Dialogue Manager - Simplified working version
"""

import re
from typing import Dict, Optional
from enum import Enum


class State(Enum):
    START = "start"
    ASKING = "asking"
    READY = "ready"


class DialogueManager:
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset the conversation"""
        self.state = State.START
        self.session = {
            "symptoms": [],
            "body_parts": [],
            "answers": {},
            "questions_asked": [],
            "current_question_index": 0,
            "last_question_id": None
        }
        
        self.question_flow = [
            {"id": "duration", "question": "How long have you had these symptoms?", "type": "duration"},
            {"id": "severity", "question": "On a scale of 1-10, how severe is your discomfort?", "type": "severity"},
            {"id": "fever", "question": "Do you have a fever?", "type": "yes_no"},
        ]
    
    def start_conversation(self):
        """Start a new conversation"""
        self.reset()
        self.state = State.ASKING
        return self.get_next_question()
    
    def get_next_question(self) -> Optional[Dict]:
        """Get the next unanswered question"""
        idx = self.session.get("current_question_index", 0)
        
        if idx >= len(self.question_flow):
            self.state = State.READY
            return None
        
        q = self.question_flow[idx]
        self.session["current_question_index"] = idx + 1
        self.session["last_question_id"] = q["id"]
        return q
    
    def process_user_input(self, user_input: str, intent: str, entities: Dict) -> Dict:
        """Process user input"""
        
        # Extract symptoms from entities
        if "symptoms" in entities:
            for s in entities["symptoms"]:
                if isinstance(s, dict):
                    symptom = s.get("value")
                    if symptom and symptom not in self.session["symptoms"]:
                        self.session["symptoms"].append(symptom)
                elif isinstance(s, str):
                    if s not in self.session["symptoms"]:
                        self.session["symptoms"].append(s)
        
        # Extract body parts
        if "body_parts" in entities:
            for b in entities["body_parts"]:
                if isinstance(b, dict):
                    part = b.get("value")
                    if part and part not in self.session["body_parts"]:
                        self.session["body_parts"].append(part)
        
        # Record answer if we're expecting one
        last_q = self.session.get("last_question_id")
        if last_q and last_q not in self.session["answers"]:
            answer = self._extract_answer(user_input, intent)
            if answer is not None:
                self.session["answers"][last_q] = answer
        
        # Get next question
        next_q = self.get_next_question()
        
        if next_q:
            return {
                "message": next_q["question"],
                "ready_for_diagnosis": False,
                "state": self.state.value
            }
        
        self.state = State.READY
        return {
            "message": "I've gathered enough information.",
            "ready_for_diagnosis": True,
            "state": self.state.value
        }
    
    def _extract_answer(self, user_input: str, intent: str):
        """Extract answer from user input"""
        text = user_input.lower().strip()
        
        if text in ['yes', 'yeah', 'yep', 'yup', 'sure']:
            return True
        if text in ['no', 'nope', 'nah', 'not']:
            return False
        
        # Duration
        match = re.search(r'(\d+)\s*(day|days|hour|hours|week|weeks)', text)
        if match:
            return match.group(0)
        
        # Severity number
        match = re.search(r'(\d{1,2})', text)
        if match and intent == "answer_severity":
            num = int(match.group(1))
            if 1 <= num <= 10:
                return f"{num}/10"
        
        # Severity words
        severity_words = ['mild', 'moderate', 'severe', 'unbearable', 'terrible']
        for word in severity_words:
            if word in text:
                return word
        
        # If it's a symptom, store it
        if intent == "report_symptom":
            return text
        
        return text if len(text) > 1 else None
    
    def get_session_summary(self) -> Dict:
        """Get session summary"""
        return {
            "symptoms": self.session.get("symptoms", []),
            "body_parts": self.session.get("body_parts", []),
            "answers": self.session.get("answers", {}),
            "state": self.state.value
        }