"""
Text Preprocessor for Medical Analyzer Chatbot
Clean version - no external file dependencies
"""

import re
from pathlib import Path


class TextPreprocessor:
    def __init__(self):
        """Initialize the preprocessor with built-in stop words"""
        self.stop_words = self._get_stop_words()
        self.symptom_dictionary = self._get_symptom_dictionary()
    
    def _get_stop_words(self):
        """Built-in stop words (no external file needed)"""
        return {
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves',
            'you', 'your', 'yours', 'yourself', 'he', 'him', 'his', 'himself',
            'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they',
            'them', 'their', 'theirs', 'themselves', 'a', 'an', 'and', 'the',
            'of', 'to', 'in', 'for', 'on', 'with', 'at', 'by', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
            'having', 'do', 'does', 'did', 'doing', 'but', 'or', 'so', 'because',
            'up', 'down', 'off', 'over', 'under', 'again', 'further', 'then',
            'once', 'here', 'there', 'all', 'any', 'both', 'each', 'few',
            'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
            'only', 'own', 'same', 'than', 'that', 'then', 'these', 'those',
            'very', 'just', 'but', 'can', 'will', 'just', 'shall'
        }
    
    def _get_symptom_dictionary(self):
        """Built-in symptom dictionary (no external file needed)"""
        return {
            "respiratory_ent": ["sore throat", "runny nose", "stuffy nose", "dry cough", 
                               "earache", "sinus pressure"],
            "digestive": ["nausea", "diarrhea", "constipation", "heartburn", 
                         "acid reflux", "bloating", "gas"],
            "neurological": ["tension headache", "fatigue", "low grade fever", 
                            "dizziness", "thunderclap headache"],
            "musculoskeletal": ["muscle soreness", "sprain", "rash", "dry skin", 
                               "itchy skin", "minor burn"]
        }
    
    def lower_case(self, text):
        """Convert text to lowercase"""
        return text.lower()
    
    def tokenize(self, text):
        """
        Split text into individual tokens (words)
        Uses regex to handle punctuation properly
        """
        if not text:
            return []
        text = re.sub(r'[^\w\s\']', ' ', text)
        return text.split()
    
    def remove_stop_words(self, tokens):
        """Remove stop words from token list"""
        return [token for token in tokens if token not in self.stop_words]
    
    def stem_word(self, word):
        """
        Simple rule-based stemmer (Porter Stemmer simplified version)
        """
        # Handle plurals
        if word.endswith('ies') and len(word) > 4:
            word = word[:-3] + 'y'
        elif word.endswith('es') and len(word) > 3:
            word = word[:-2]
        elif word.endswith('s') and len(word) > 2 and not word.endswith('ss'):
            word = word[:-1]
        
        # Handle -ing endings
        if word.endswith('ing') and len(word) > 5:
            word = word[:-3]
            if word.endswith('e'):
                word = word[:-1]
        
        # Handle -ed endings
        if word.endswith('ed') and len(word) > 4:
            word = word[:-2]
            if word.endswith('e'):
                word = word[:-1]
        
        # Handle -er, -est
        if word.endswith('er') and len(word) > 4:
            word = word[:-2]
        elif word.endswith('est') and len(word) > 5:
            word = word[:-3]
        
        # Handle -ly adverbs
        if word.endswith('ly') and len(word) > 4:
            word = word[:-2]
        
        return word
    
    def lemmatize_simple(self, word):
        """
        Simple rule-based lemmatizer for common medical terms
        """
        lemmas = {
            'hurting': 'hurt',
            'hurts': 'hurt',
            'ached': 'ache',
            'aching': 'ache',
            'swollen': 'swell',
            'swelling': 'swell',
            'vomiting': 'vomit',
            'vomited': 'vomit',
            'dizzy': 'dizziness',
            'fatigued': 'fatigue',
            'burning': 'burn',
            'burned': 'burn',
            'itchy': 'itch',
            'itching': 'itch'
        }
        return lemmas.get(word, word)
    
    def calculate_levenshtein_distance(self, word1, word2):
        """Calculate Levenshtein edit distance between two words"""
        len1, len2 = len(word1), len(word2)
        dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
        
        for i in range(len1 + 1):
            dp[i][0] = i
        for j in range(len2 + 1):
            dp[0][j] = j
        
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                if word1[i-1] == word2[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]) + 1
        
        return dp[len1][len2]
    
    def spell_correct(self, word, max_distance=2):
        """Safer spell correction - only corrects obvious typos"""
        if len(word) < 4 or word in self.stop_words:
            return word
        
        safe_words = {'chest', 'pain', 'head', 'hurt', 'fever', 'cough', 
                     'throat', 'nose', 'stomach', 'day', 'days', 'feel', 
                     'dizzy', 'nauseous', 'breathe', 'properly', 'can\'t',
                     'three', 'two', 'one', 'four', 'five'}
        
        if word in safe_words:
            return word
        
        # Flatten symptom dictionary
        all_medical_terms = set()
        for category, terms in self.symptom_dictionary.items():
            for term in terms:
                for subword in term.split():
                    if len(subword) >= 4:
                        all_medical_terms.add(subword)
        
        best_match = word
        best_distance = float('inf')
        
        for medical_term in all_medical_terms:
            if abs(len(word) - len(medical_term)) <= 2:
                distance = self.calculate_levenshtein_distance(word, medical_term)
                if distance == 1 and distance < best_distance:
                    best_distance = distance
                    best_match = medical_term
        
        return best_match
    
    def preprocess(self, text, do_spell_correction=True):
        """Main preprocessing pipeline"""
        if not text or not isinstance(text, str):
            return []
        
        text = self.lower_case(text)
        tokens = self.tokenize(text)
        
        if do_spell_correction:
            tokens = [self.spell_correct(token) for token in tokens]
        
        tokens = self.remove_stop_words(tokens)
        tokens = [self.stem_word(token) for token in tokens]
        tokens = [self.lemmatize_simple(token) for token in tokens]
        
        return tokens
    
    def preprocess_for_intent(self, text):
        """Light preprocessing specifically for intent classification"""
        if not text or not isinstance(text, str):
            return ""
        
        text = self.lower_case(text)
        tokens = self.tokenize(text)
        tokens = [self.spell_correct(token) for token in tokens]
        
        return " ".join(tokens)


# Test the preprocessor
if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    
    test_inputs = [
        "I have a sore throat and it's really hurting",
        "My head hurts for three days",
        "i feel dizzy and nauseous",
        "Can't breathe properly",
        "I have chest pain",
        "my stumach is hurting and i have dhiarrea"
    ]
    
    print("=" * 60)
    print("TEXT PREPROCESSOR TEST")
    print("=" * 60)
    
    for test in test_inputs:
        print(f"\nOriginal: {test}")
        processed = preprocessor.preprocess(test)
        print(f"Processed tokens: {processed}")
        print(f"For intent: {preprocessor.preprocess_for_intent(test)}")
        print("-" * 40)