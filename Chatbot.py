"""
Medical AI Chatbot — Fine-Tuned DistilBERT

Install:
    pip install transformers torch scikit-learn pandas numpy
    (Bio_ClinicalBERT downloads automatically on first run — ~400MB, once only)

First run:
    - Downloads distilbert-base-uncased (~268MB) + Bio_ClinicalBERT (~400MB)
    - Fine-tunes classification model on your dataset (~32 min CPU)
    - Saves to ./saved_model/ — all subsequent runs load instantly
    - NER model cached to HuggingFace cache automatically
"""


import os, json, re, random, warnings, math, datetime # this is used across all files for various utilities (dataset loading, text processing, randomization, etc.)
warnings.filterwarnings("ignore") # this is used to suppress warnings from transformers and PyTorch for cleaner output, especially during model loading and training.

from pathlib import Path # this is used in model loading/saving
from typing import List, Dict, Optional, Set, Tuple # this is used in type hints across all files
from collections import Counter # this is used in DatasetLoader for symptom rarity counting and disease scoring
import itertools #this is used in TrainingDataGenerator for creating symptom combinations in training samples

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

from transformers import ( #this is used in MedicalModelTrainer for loading the DistilBERT model and tokenizer, and for training utilities
    DistilBertTokenizerFast, #this is the tokenizer for DistilBERT, used to convert text into token IDs for model input
    DistilBertForSequenceClassification, #this is the DistilBERT model architecture with a classification head, used for fine-tuning on the medical dataset
    Trainer, #this is the HuggingFace Trainer class, which simplifies the training loop and evaluation for the model
    TrainingArguments,# this is used to specify training hyperparameters and configurations for the Trainer
    EarlyStoppingCallback, #this is a callback used during training to stop early if the validation loss doesn't improve for a certain number of epochs, preventing overfitting and saving time.
)

try:
    import torch # this is used for tensor operations and model handling in PyTorch, which is the underlying framework for the HuggingFace Transformers library. It's essential for training and inference with the DistilBERT model.
    from torch.utils.data import Dataset as TorchDataset # this is used to create a custom Dataset class (MedicalDataset) that can be fed into the HuggingFace Trainer for training the model. It allows us to define how the data is accessed and returned during training.
    TORCH_AVAILABLE = True
except ImportError: 
    TORCH_AVAILABLE = False
    print("⚠️  PyTorch not found. Run: pip install torch")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — DATASET LOADER
# ═══════════════════════════════════════════════════════════════════════════════

class DatasetLoader:
    """
    Loads the JSON dataset with pandas.
    All disease names, symptom vocabulary, and question topics
    come entirely from the file
    """

    def __init__(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        self.df       = pd.DataFrame(raw)
        self.diseases = raw

        self.disease_names: List[str] = self.df['disease'].tolist()
        self.label_map: Dict[str, int] = {
            name: i for i, name in enumerate(self.disease_names)
        }
        self.idx_to_label: Dict[int, str] = {
            i: name for name, i in self.label_map.items()
        }

        all_syms: Set[str] = set()
        for d in raw:
            all_syms.update(d.get('symptoms', []))
        self.all_symptoms: List[str] = sorted(all_syms)
        self.all_symptoms_set: Set[str] = set(self.all_symptoms)

        self.disease_symptom_map: Dict[str, Set[str]] = {
            d['disease']: set(d.get('symptoms', []))
            for d in raw
        }

        self.symptom_rarity: Dict[str, int] = Counter()
        for d in raw:
            for s in d.get('symptoms', []):
                self.symptom_rarity[s] += 1

        self.symptom_questions: Dict[str, str] = {
            s: self._make_question(s) for s in self.all_symptoms
        }

        print(f"\n📊 Dataset loaded:")
        print(f"   Diseases        : {len(self.disease_names)}")
        print(f"   Unique symptoms : {len(self.all_symptoms)}")
        print(f"   Avg syms/disease: {self.df['symptoms'].apply(len).mean():.1f}")

    # Human-readable overrides for awkward auto-generated questions
    QUESTION_OVERRIDES = {
        "abdominal_pain_in_stomach":          "Do you have abdominal pain?",
        "sudden_severe_abdominal_pain_in_stomach": "Do you have sudden severe abdominal pain?",
        "abdominal_pain_if_internal":          "Do you have abdominal pain?",
        "drawing_legs_to_stomach":             "Are you drawing your legs toward your stomach (like cramping)?",
        "worse_at_rest":                       "Does the pain get worse when you are resting?",
        "worse_at_night":                      "Do your symptoms get worse at night?",
        "relief_with_movement":                "Do you get relief when you move around?",
        "often_asymptomatic":                  "Do you have any other symptoms you haven't mentioned?",
        "often_no_symptoms":                   "Do you have any other symptoms?",
        "pain":                                "Can you describe where the pain is?",
        "magnetic_gait":                       "Do you have difficulty walking, as if your feet are stuck to the floor?",
        "shuffling_gait":                      "Do you shuffle your feet when you walk?",
        "asynchronous_development":            "Did you develop some skills faster than others growing up?",
        "symmetrical_joint_involvement":       "Are the same joints affected on both sides of your body?",
        "gottron_papules_on_knuckles":         "Do you have raised red bumps on your knuckles?",
        "kayser_fleischer_rings_in_eyes":      "Have you been told you have golden-brown rings around your iris?",
        "rem_sleep_disorder":                  "Do you act out your dreams physically while sleeping?",
        "mtn_eye_movement":                    "Do your eyes move involuntarily?",
    }

    def _make_question(self, symptom: str) -> str:
        # Check override first
        if symptom in self.QUESTION_OVERRIDES:
            return self.QUESTION_OVERRIDES[symptom]

        r = symptom.replace('_', ' ')
        starters = ('difficulty', 'loss of', 'inability', 'excessive',
                    'frequent', 'persistent', 'sudden', 'rapid', 'slow',
                    'severe', 'extreme', 'chronic', 'acute')
        adjectives = ('swollen', 'bloated', 'numb', 'weak', 'blurred',
                      'cloudy', 'dark', 'pale', 'stiff', 'irregular')
        if any(r.startswith(s) for s in starters):
            return f"Are you experiencing {r}?"
        if any(r.startswith(a) for a in adjectives):
            return f"Is your {r}?"
        if r.endswith(('ing', 'ness', 'tion', 'ity', 'ache')):
            return f"Are you experiencing {r}?"
        return f"Do you have {r}?"


    # ── Symptom override rules ────────────────────────────────────────────────
    # STRICT: only true pathognomonic combos where delay = death.
    # These give a large score BOOST (not forced 1.0) to the right disease.
    # General symptom combos (chest pain + SOB) are NOT overrides —
    # they match too many diseases and should go through normal scoring.
    SYMPTOM_OVERRIDES = {
        # Stroke — FAST criteria (3 specific neurological signs together)
        frozenset(["facial_drooping", "arm_weakness", "slurred_speech"])              : "Stroke",
        frozenset(["facial_drooping", "arm_weakness", "sudden_weakness"])             : "Stroke",
        frozenset(["facial_drooping", "slurred_speech", "severe_headache"])           : "Stroke",
        # Heart Attack — must include arm/jaw pain (not just chest pain alone)
        frozenset(["chest_pain", "arm_pain", "jaw_pain"])                             : "Heart Attack",
        frozenset(["chest_pain", "arm_pain", "sweating", "nausea"])                  : "Heart Attack",
        # Meningitis — stiff neck is the key discriminator
        frozenset(["stiff_neck", "high_fever", "severe_headache", "light_sensitivity"]) : "Meningitis",
        frozenset(["stiff_neck", "severe_headache", "skin_rash"])                     : "Meningitis",
        # Anaphylaxis — throat swelling is pathognomonic
        frozenset(["throat_swelling", "difficulty_breathing", "low_blood_pressure"]) : "Anaphylaxis",
        frozenset(["throat_swelling", "rapid_heart_rate", "skin_rash"])              : "Anaphylaxis",
        # PE — coughing blood is the key discriminator
        frozenset(["shortness_of_breath", "coughing_blood", "leg_swelling"])         : "Pulmonary Embolism",
        frozenset(["chest_pain", "coughing_blood", "rapid_heart_rate"])              : "Pulmonary Embolism",
        # Sepsis — confusion is the key discriminator
        frozenset(["high_fever", "rapid_heart_rate", "confusion", "rapid_breathing"]) : "Sepsis",
    }

    # How much to boost the overridden disease score (additive, not forced to 1.0)
    OVERRIDE_BOOST = 150.0

    def _apply_overrides(self, confirmed: Set[str]) -> Optional[str]:
        """
        Returns disease name if a strict override matches, else None.
        Only fires when ALL symptoms in the frozenset are confirmed.
        """
        for symptom_set, disease_name in self.SYMPTOM_OVERRIDES.items():
            if symptom_set.issubset(confirmed):
                return disease_name
        return None

    def score_diseases(self,
                       confirmed: Set[str],
                       ruled_out: Set[str]) -> List[Tuple[float, Dict]]:
        """
        Scores every disease based on confirmed and ruled-out symptoms.
        Applies override rules first — if a pathognomonic symptom combo
        is confirmed, that disease gets score 999 (guaranteed top rank).

        Formula (non-override diseases):
          + match_score  = (confirmed ∩ disease_symptoms / total_disease_symptoms)
                           × disease_weight × 100
          - penalty      = ruled_out symptoms in disease × 25
                         + confirmed symptoms NOT in disease × 5
        """
        override_disease = self._apply_overrides(confirmed)

        scores = []
        for disease in self.diseases:
            d_symptoms = set(disease.get('symptoms', []))
            weight     = disease.get('weight', 1.0)
            if not d_symptoms:
                continue

            matched      = confirmed & d_symptoms
            mismatched   = confirmed - d_symptoms
            contradicted = ruled_out & d_symptoms

            match_score  = (len(matched) / len(d_symptoms)) * weight * 100
            penalty      = (len(contradicted) * 25) + (len(mismatched) * 5)
            final_score  = match_score - penalty

            # Override: boost matched disease heavily but keep it proportional
            # OVERRIDE_BOOST (150) >> any normal score, but doesn't fake 100%
            if override_disease and disease['disease'] == override_disease:
                final_score = self.OVERRIDE_BOOST

            if final_score > 0 or matched:
                scores.append((final_score, disease))

        scores.sort(key=lambda x: x[0], reverse=True)
        return scores

    # Symptom keys that should never be asked as questions
    # (too generic, clinical jargon, or contain demographic qualifiers)
    SKIP_SYMPTOMS = {
        "pain", "abdominal_pain_in_stomach", "sudden_severe_abdominal_pain_in_stomach",
        "abdominal_pain_if_internal", "drawing_legs_to_stomach",
        "worse_at_rest", "worse_at_night", "relief_with_movement",
        "often_asymptomatic", "often_no_symptoms", "usually_asymptomatic",
        "varied_behavior", "symptoms_improve_on_weekends",
        "symptoms_improve_away_from_building",
    }

    def best_next_symptom(self,
                          confirmed: Set[str],
                          ruled_out: Set[str],
                          asked: Set[str],
                          candidates: List[Tuple[float, Dict]]) -> Optional[str]:
        """
        
        A symptom present in ~50% of candidates gives the best split:
          - If YES → eliminates half the candidates
          - If NO  → eliminates the other half
        This is measured by binary entropy H(p) = -p·log2(p) - (1-p)·log2(1-p).

        Falls back to rarest symptom of top disease if no split found.
        """
        # Exclude symptoms that make bad questions
        unasked = self.all_symptoms_set - asked - self.SKIP_SYMPTOMS

        if not candidates or not unasked:
            return None

        candidate_diseases = [d for _, d in candidates]
        n = len(candidate_diseases)

        best_symptom = None
        best_entropy = -1.0

        for symptom in unasked:
            with_sym = sum(
                1 for d in candidate_diseases
                if symptom in d.get('symptoms', [])
            )
            without_sym = n - with_sym

            # Skip symptoms that don't split at all
            if with_sym == 0 or without_sym == 0:
                continue

            # Binary entropy — peaks at 1.0 when split is exactly 50/50
            p       = with_sym / n
            entropy = -(p * math.log2(p) + (1 - p) * math.log2(1 - p))

            if entropy > best_entropy:
                best_entropy = entropy
                best_symptom = symptom

        # Fallback: rarest unasked symptom of the top candidate
        if best_symptom is None and candidates:
            top_disease_name = candidates[0][1]['disease']
            top_syms = self.disease_symptom_map.get(top_disease_name, set())
            remaining = top_syms - asked
            if remaining:
                best_symptom = min(
                    remaining,
                    key=lambda s: self.symptom_rarity.get(s, 999)
                )

        return best_symptom

    def get_disease(self, name: str) -> Optional[Dict]:
        for d in self.diseases:
            if d['disease'] == name:
                return d
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — TRAINING DATA GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

class TrainingDataGenerator:
    TEMPLATES = [
        "I have {syms}",
        "I am experiencing {syms}",
        "I've been having {syms}",
        "My symptoms include {syms}",
        "I feel {syms}",
        "I've been feeling {syms}",
        "I'm suffering from {syms}",
        "I woke up with {syms}",
        "I've had {syms} for a while",
        "Feeling really bad, I have {syms}",
        "Something is wrong, I have {syms}",
        "I feel terrible, {syms}",
        "I am really sick with {syms}",
        "I feel awful, I have {syms}",
        "I can barely function, I have {syms}",
        "I feel like I'm dying, I have {syms}",
    ]

    def __init__(self, loader: DatasetLoader, seed: int = 42):
        self.loader = loader
        random.seed(seed)

    def _syms_to_text(self, symptoms: List[str],
                      template: str = None) -> str:
        readable = [s.replace('_', ' ') for s in symptoms]
        if len(readable) == 1:
            sym_text = readable[0]
        elif len(readable) == 2:
            sym_text = f"{readable[0]} and {readable[1]}"
        else:
            sym_text = ", ".join(readable[:-1]) + f" and {readable[-1]}"
        if template is None:
            template = random.choice(self.TEMPLATES)
        return template.format(syms=sym_text)

    def generate(self) -> Tuple[List[str], List[int]]:
        texts:  List[str] = []
        labels: List[int] = []

        for disease in self.loader.diseases:
            name  = disease['disease']
            syms  = disease.get('symptoms', [])
            desc  = disease.get('description', '')
            label = self.loader.label_map[name]

            if not syms:
                continue

            for tmpl in self.TEMPLATES:
                texts.append(self._syms_to_text(syms, tmpl))
                labels.append(label)

            for combo in itertools.combinations(syms, min(3, len(syms))):
                texts.append(self._syms_to_text(list(combo)))
                labels.append(label)

            if len(syms) >= 2:
                for combo in itertools.combinations(syms, 2):
                    texts.append(self._syms_to_text(list(combo)))
                    labels.append(label)

            for sym in syms:
                for tmpl in self.TEMPLATES[:4]:
                    texts.append(self._syms_to_text([sym], tmpl))
                    labels.append(label)

            if desc:
                texts.append(desc)
                labels.append(label)
                texts.append(f"patient presents with {desc.lower()}")
                labels.append(label)
                texts.append(f"I think I have {name.lower()}, {desc.lower()}")
                labels.append(label)

            texts.append(f"I have {name.lower()}")
            labels.append(label)
            texts.append(f"I think it is {name.lower()}")
            labels.append(label)

        combined = list(zip(texts, labels))
        random.shuffle(combined)
        texts, labels = zip(*combined)

        print(f"\n📝 Training data generated:")
        print(f"   Total samples : {len(texts)}")
        print(f"   Diseases      : {len(set(labels))}")
        print(f"   Sample: '{texts[0]}' → {self.loader.idx_to_label[labels[0]]}")

        return list(texts), list(labels)


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — PYTORCH DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class MedicalDataset(TorchDataset if TORCH_AVAILABLE else object):
    def __init__(self, encodings: Dict, labels: List[int]):
        self.encodings = encodings
        self.labels    = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        import torch
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — MODEL TRAINER
# ═══════════════════════════════════════════════════════════════════════════════

class MedicalModelTrainer:
    MODEL_NAME  = "distilbert-base-uncased"
    SAVE_PATH   = "./saved_model"
    MAX_LEN     = 128
    BATCH_SIZE  = 16
    EPOCHS      = 5

    def __init__(self, num_labels: int):
        self.num_labels = num_labels
        self.tokenizer  = None
        self.model      = None

    def _load_tokenizer(self):
        print(f"  🔄 Loading tokenizer: {self.MODEL_NAME}...")
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(self.MODEL_NAME)
        print(f"  ✅ Tokenizer ready")

    def _tokenize(self, texts: List[str]) -> Dict:
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.MAX_LEN,
            return_tensors='pt'
        )

    def train(self, texts: List[str], labels: List[int]):
        if not TORCH_AVAILABLE:
            print("⚠️  PyTorch required.")
            return False

        self._load_tokenizer()

        tr_texts, va_texts, tr_labels, va_labels = train_test_split(
            texts, labels, test_size=0.15, random_state=42, stratify=labels
        )
        print(f"  Train: {len(tr_texts)} | Val: {len(va_texts)}")

        print(f"  🔄 Tokenizing...")
        tr_enc = self._tokenize(tr_texts)
        va_enc = self._tokenize(va_texts)

        tr_dataset = MedicalDataset(tr_enc, tr_labels)
        va_dataset = MedicalDataset(va_enc, va_labels)

        print(f"  🔄 Loading {self.MODEL_NAME}...")
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.MODEL_NAME,
            num_labels=self.num_labels,
            ignore_mismatched_sizes=True,
        )

        import torch as _torch
        import transformers as _tr
        use_cpu = not (TORCH_AVAILABLE and _torch.cuda.is_available())
        try:
            _ver = tuple(int(x) for x in _tr.__version__.split(".")[:2])
        except Exception:
            _ver = (4, 0)

        training_kwargs = dict(
            output_dir                  = "./training_checkpoints",
            num_train_epochs            = self.EPOCHS,
            per_device_train_batch_size = self.BATCH_SIZE,
            per_device_eval_batch_size  = self.BATCH_SIZE,
            save_strategy               = "epoch",
            load_best_model_at_end      = True,
            metric_for_best_model       = "eval_loss",
            greater_is_better           = False,
            logging_steps               = 50,
            logging_dir                 = "./logs",
            save_total_limit            = 2,
            report_to                   = "none",
            disable_tqdm                = False,
        )
        if _ver >= (4, 41):
            training_kwargs["eval_strategy"] = "epoch"
        else:
            training_kwargs["evaluation_strategy"] = "epoch"
        if use_cpu:
            if _ver >= (4, 36):
                training_kwargs["use_cpu"] = True
            else:
                training_kwargs["no_cuda"] = True

        args = TrainingArguments(**training_kwargs)

        def compute_metrics(eval_pred):
            logits, lbls = eval_pred
            preds = np.argmax(logits, axis=-1)
            return {"accuracy": accuracy_score(lbls, preds)}

        trainer = Trainer(
            model           = self.model,
            args            = args,
            train_dataset   = tr_dataset,
            eval_dataset    = va_dataset,
            compute_metrics = compute_metrics,
            callbacks       = [EarlyStoppingCallback(early_stopping_patience=2)],
        )

        print(f"\n  Fine-tuning DistilBERT...")
        trainer.train()

        metrics = trainer.evaluate()
        print(f"\n  📊 Val accuracy: {metrics.get('eval_accuracy', 0):.1%}")

        os.makedirs(self.SAVE_PATH, exist_ok=True)
        self.model.save_pretrained(self.SAVE_PATH)
        self.tokenizer.save_pretrained(self.SAVE_PATH)
        print(f"  💾 Saved to {self.SAVE_PATH}/")
        return True

    def load(self) -> bool:
        if not Path(self.SAVE_PATH).exists():
            return False
        try:
            print(f"  🔄 Loading fine-tuned model from {self.SAVE_PATH}...")
            self.tokenizer = DistilBertTokenizerFast.from_pretrained(self.SAVE_PATH)
            self.model     = DistilBertForSequenceClassification.from_pretrained(self.SAVE_PATH)
            self.model.eval()
            print(f"  ✅ Model loaded. Labels: {self.model.config.num_labels}")
            return True
        except Exception as e:
            print(f"  ⚠️  Could not load: {e}")
            return False

    def incremental_finetune(self, texts: List[str], labels: List[int],
                              epochs: int = 2):
        """
        Fine-tune the ALREADY LOADED model on a small set of new samples.
        Called by ActiveLearningLogger when wrong cases accumulate.
        Does NOT retrain from scratch — continues from current weights.
        Saves back to SAVE_PATH when done.
        """
        if not TORCH_AVAILABLE or self.model is None or self.tokenizer is None:
            print("  ⚠️  Model not loaded — cannot fine-tune.")
            return

        import torch as _torch
        import transformers as _tr

        print(f"  Incremental fine-tune: {len(texts)} samples, {epochs} epochs")

        enc = self.tokenizer(
            texts, truncation=True, padding=True,
            max_length=self.MAX_LEN, return_tensors="pt"
        )
        dataset = MedicalDataset(enc, labels)

        try:
            _ver = tuple(int(x) for x in _tr.__version__.split(".")[:2])
        except Exception:
            _ver = (4, 0)

        use_cpu = not _torch.cuda.is_available()
        kwargs  = dict(
            output_dir                  = "./al_checkpoints",
            num_train_epochs            = epochs,
            per_device_train_batch_size = 8,
            save_strategy               = "no",
            logging_steps               = 10,
            report_to                   = "none",
            disable_tqdm                = False,
        )
        if use_cpu:
            kwargs["use_cpu" if _ver >= (4, 36) else "no_cuda"] = True

        args    = TrainingArguments(**kwargs)
        trainer = Trainer(model=self.model, args=args, train_dataset=dataset)
        trainer.train()

        # Save updated model back
        self.model.save_pretrained(self.SAVE_PATH)
        self.tokenizer.save_pretrained(self.SAVE_PATH)
        print(f"  💾 Updated model saved to {self.SAVE_PATH}/")


    def predict(self, text: str, top_k: int = 5) -> List[Tuple[int, float]]:
        if self.model is None or self.tokenizer is None:
            return []
        import torch
        enc = self.tokenizer(
            text, truncation=True, padding=True,
            max_length=self.MAX_LEN, return_tensors='pt'
        )
        with torch.no_grad():
            logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[0].numpy()
        top   = np.argsort(probs)[::-1][:top_k]
        return [(int(i), float(probs[i])) for i in top]


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — SYMPTOM EXTRACTOR
# ═══════════════════════════════════════════════════════════════════════════════
class SymptomExtractor:
    """
    Keyword + synonym extractor.
    Matches dataset symptom keys AND understands natural language synonyms.
    Example: "stomach hurts" → stomach_pain, "throwing up" → vomiting,
             "can't sleep" → difficulty_sleeping, "dizzy" → dizziness
    """

    # ── Synonym map ───────────────────────────────────────────────────────
    # Maps natural language phrases → dataset symptom keys
    # Ordered longest-first so "throwing up blood" matches before "throwing up"
    SYNONYMS = {
        # Pain synonyms
        "stomach ache":            "stomach_pain",
        "stomach hurts":           "stomach_pain",
        "my stomach hurts":        "stomach_pain",
        "tummy ache":              "stomach_pain",
        "belly ache":              "stomach_pain",
        "belly pain":              "stomach_pain",
        "abdominal pain":          "abdominal_pain",
        "tummy pain":              "stomach_pain",
        "gut pain":                "stomach_pain",
        "chest hurts":             "chest_pain",
        "chest is hurting":        "chest_pain",
        "pain in my chest":        "chest_pain",
        "pressure in chest":       "chest_pain",
        "chest pressure":          "chest_pain",
        "chest tightness":         "chest_tightness",
        "tight chest":             "chest_tightness",
        "head hurts":              "headache",
        "head is killing me":      "headache",
        "head is pounding":        "headache",
        "pounding head":           "headache",
        "my head is pounding":     "headache",
        "head pain":               "headache",
        "migraine":                "headache",
        "back hurts":              "back_pain",
        "my back hurts":           "back_pain",
        "back is killing me":      "back_pain",
        "lower back pain":         "back_pain",
        "neck hurts":              "neck_pain",
        "neck is stiff":           "stiff_neck",
        "stiff neck":              "stiff_neck",
        "joint pain":              "joint_pain",
        "joints ache":             "joint_pain",
        "joints hurt":             "joint_pain",
        "achy joints":             "joint_pain",
        "bone pain":               "bone_pain",
        "muscle pain":             "muscle_pain",
        "muscle ache":             "muscle_pain",
        "muscles ache":            "muscle_pain",
        "body aches":              "body_ache",
        "whole body hurts":        "body_ache",
        "everything hurts":        "body_ache",
        "ear hurts":               "ear_pain",
        "ear is hurting":          "ear_pain",
        "ear ache":                "ear_pain",
        "eye hurts":               "eye_pain",
        "eyes hurt":               "eye_pain",
        "pain behind eyes":        "eye_pain",
        "pain behind my eyes":     "eye_pain",
        "throat hurts":            "sore_throat",
        "my throat hurts":         "sore_throat",
        "sore throat":             "sore_throat",
        "throat is sore":          "sore_throat",
        "hard to swallow":         "difficulty_swallowing",
        "trouble swallowing":      "difficulty_swallowing",
        "cant swallow":            "difficulty_swallowing",
        "pain when swallowing":    "difficulty_swallowing",
        "leg hurts":               "leg_pain",
        "legs hurt":               "leg_pain",
        "leg is hurting":          "leg_pain",
        "knee hurts":              "knee_pain",
        "knee is swollen":         "knee_swelling",
        "ankle hurts":             "joint_pain",
        "foot hurts":              "foot_pain",
        "heel hurts":              "heel_pain",
        "wrist hurts":             "wrist_pain",
        "shoulder hurts":          "shoulder_pain",
        "shoulder is stiff":       "shoulder_stiffness",
        "elbow hurts":             "elbow_pain",
        # Breathing synonyms
        "cant breathe":            "shortness_of_breath",
        "hard to breathe":         "shortness_of_breath",
        "trouble breathing":       "shortness_of_breath",
        "short of breath":         "shortness_of_breath",
        "out of breath":           "shortness_of_breath",
        "breathless":              "shortness_of_breath",
        "difficulty breathing":    "shortness_of_breath",
        "wheezing":                "wheezing",
        "chest is tight":          "chest_tightness",
        # Nausea/vomiting synonyms
        "throwing up":             "vomiting",
        "threw up":                "vomiting",
        "been sick":               "vomiting",
        "getting sick":            "vomiting",
        "puking":                  "vomiting",
        "puke":                    "vomiting",
        "feel like throwing up":   "nausea",
        "feel like puking":        "nausea",
        "feel nauseated":          "nausea",
        "feel sick to my stomach": "nausea",
        "sick to my stomach":      "nausea",
        "queasy":                  "nausea",
        "want to vomit":           "nausea",
        # Fatigue synonyms
        "exhausted":               "fatigue",
        "so tired":                "fatigue",
        "very tired":              "fatigue",
        "extremely tired":         "fatigue",
        "worn out":                "fatigue",
        "drained":                 "fatigue",
        "no energy":               "fatigue",
        "low energy":              "fatigue",
        "feel weak":               "fatigue",
        "weakness":                "muscle_weakness",
        "weak":                    "muscle_weakness",
        "no strength":             "muscle_weakness",
        # Fever/temperature synonyms
        "high temperature":        "fever",
        "running a fever":         "fever",
        "got a fever":             "fever",
        "have a fever":            "fever",
        "feel hot":                "fever",
        "burning up":              "fever",
        "feel cold":               "chills",
        "feeling cold":            "chills",
        "chills":                  "chills",
        "shivering":               "shivering",
        "sweating":                "sweating",
        "night sweats":            "night_sweats",
        "sweating at night":       "night_sweats",
        # Skin synonyms
        "rash":                    "skin_rash",
        "skin rash":               "skin_rash",
        "itchy":                   "itching",
        "itching":                 "itching",
        "skin is itchy":           "itching",
        "hives":                   "raised_welts",
        "red skin":                "skin_redness",
        "skin is red":             "skin_redness",
        "swollen":                 "swelling",
        "swelling":                "swelling",
        "puffy":                   "swelling",
        "blisters":                "blisters",
        "dry skin":                "dry_skin",
        "skin is dry":             "dry_skin",
        "yellow skin":             "jaundice",
        "skin is yellow":          "jaundice",
        "yellowish":               "jaundice",
        "pale":                    "pale_skin",
        "pale skin":               "pale_skin",
        "look pale":               "pale_skin",
        # Digestive synonyms
        "diarrhea":                "diarrhea",
        "loose stools":            "diarrhea",
        "runny stool":             "diarrhea",
        "constipated":             "constipation",
        "cant go to bathroom":     "constipation",
        "bloated":                 "bloating",
        "bloating":                "bloating",
        "feel bloated":            "bloating",
        "gassy":                   "gas",
        "gas":                     "gas",
        "heartburn":               "heartburn",
        "acid reflux":             "heartburn",
        "indigestion":             "indigestion",
        "upset stomach":           "stomach_pain",
        "stomach upset":           "stomach_pain",
        "blood in stool":          "blood_in_stool",
        "blood in poop":           "blood_in_stool",
        "poop is black":           "dark_stools",
        "dark stool":              "dark_stools",
        "lost appetite":           "loss_of_appetite",
        "no appetite":             "loss_of_appetite",
        "dont want to eat":        "loss_of_appetite",
        "cant eat":                "loss_of_appetite",
        "lost weight":             "weight_loss",
        "losing weight":           "weight_loss",
        "gained weight":           "weight_gain",
        "gaining weight":          "weight_gain",
        # Urinary synonyms
        "peeing a lot":            "frequent_urination",
        "urinating a lot":         "frequent_urination",
        "pee often":               "frequent_urination",
        "burning when i pee":      "painful_urination",
        "pain when peeing":        "painful_urination",
        "painful urination":       "painful_urination",
        "blood in urine":          "blood_in_urine",
        "blood in pee":            "blood_in_urine",
        "urine is dark":           "dark_urine",
        "dark pee":                "dark_urine",
        "cloudy pee":              "cloudy_urine",
        "cloudy urine":            "cloudy_urine",
        # Mental/neuro synonyms
        "dizzy":                   "dizziness",
        "dizziness":               "dizziness",
        "feel dizzy":              "dizziness",
        "lightheaded":             "dizziness",
        "light headed":            "dizziness",
        "feel faint":              "dizziness",
        "room is spinning":        "spinning_sensation",
        "world is spinning":       "spinning_sensation",
        "confused":                "confusion",
        "cant think straight":     "confusion",
        "brain fog":               "difficulty_concentrating",
        "cant concentrate":        "difficulty_concentrating",
        "cant focus":              "difficulty_concentrating",
        "forgetful":               "memory_loss",
        "memory problems":         "memory_loss",
        "trouble sleeping":        "difficulty_sleeping",
        "cant sleep":              "difficulty_sleeping",
        "insomnia":                "difficulty_sleeping",
        "wake up a lot":           "waking_frequently",
        "sleepy":                  "excessive_daytime_sleepiness",
        "always tired":            "fatigue",
        "drowsy":                  "excessive_daytime_sleepiness",
        "anxious":                 "excessive_worry",
        "anxiety":                 "excessive_worry",
        "stressed":                "excessive_worry",
        "depressed":               "persistent_sadness",
        "sad all the time":        "persistent_sadness",
        "feel hopeless":           "feelings_of_worthlessness",
        "mood swings":             "mood_swings",
        "irritable":               "irritability",
        "easily angry":            "irritability",
        # Eyes/ears synonyms
        "blurry vision":           "blurred_vision",
        "blurred vision":          "blurred_vision",
        "cant see well":           "blurred_vision",
        "vision is blurry":        "blurred_vision",
        "double vision":           "vision_problems",
        "seeing double":           "vision_problems",
        "light hurts my eyes":     "light_sensitivity",
        "light bothers me":        "light_sensitivity",
        "sensitive to light":      "light_sensitivity",
        "eyes are red":            "red_eyes",
        "red eyes":                "red_eyes",
        "eyes are watery":         "tearing",
        "watery eyes":             "tearing",
        "eye discharge":           "eye_discharge",
        "crusty eyes":             "crusty_eyes",
        "ringing in ears":         "ringing_in_ears",
        "ears are ringing":        "ringing_in_ears",
        "cant hear well":          "hearing_loss",
        "hearing loss":            "hearing_loss",
        # Heart synonyms
        "heart racing":            "rapid_heart_rate",
        "heart is racing":         "rapid_heart_rate",
        "heart beating fast":      "rapid_heart_rate",
        "fast heartbeat":          "rapid_heart_rate",
        "palpitations":            "irregular_heartbeat",
        "heart fluttering":        "irregular_heartbeat",
        "heart skipping":          "irregular_heartbeat",
        "heart pounding":          "rapid_heart_rate",
        # Respiratory synonyms
        "runny nose":              "runny_nose",
        "stuffy nose":             "congestion",
        "blocked nose":            "congestion",
        "nose is blocked":         "congestion",
        "nose is running":         "runny_nose",
        "sneezing":                "sneezing",
        "coughing":                "cough",
        "bad cough":               "cough",
        "coughing up blood":       "coughing_blood",
        "cough up blood":          "coughing_blood",
        "coughing blood":          "coughing_blood",
        "coughing a lot":          "cough",
        "cant stop coughing":      "persistent_cough",
        "mucus":                   "mucus_production",
        "phlegm":                  "mucus_production",
        # Mouth/nose synonyms
        "dry mouth":               "dry_mouth",
        "mouth is dry":            "dry_mouth",
        "mouth sores":             "mouth_sores",
        "bleeding gums":           "bleeding_gums",
        "gums are bleeding":       "bleeding_gums",
        "nosebleed":               "nosebleed",
        "nose is bleeding":        "nosebleed",
        "lost sense of smell":     "loss_of_smell",
        "cant smell":              "loss_of_smell",
        "lost sense of taste":     "loss_of_taste",
        "cant taste":              "loss_of_taste",
        "food has no taste":       "loss_of_taste",
        # Hair/nails
        "hair falling out":        "hair_loss",
        "losing hair":             "hair_loss",
        "hair loss":               "hair_loss",
        # General
        "not feeling well":        "fatigue",
        "feel bad":                "fatigue",
        "feel awful":              "fatigue",
        "feel terrible":           "fatigue",
        "feel like crap":          "fatigue",
        "feel sick":               "nausea",
        "under the weather":       "fatigue",
        "feeling off":             "fatigue",
        "excessive thirst":        "excessive_thirst",
        "very thirsty":            "excessive_thirst",
        "always thirsty":          "excessive_thirst",
        "drinking a lot":          "excessive_thirst",
        "bruising easily":         "easy_bruising",
        "bruise easily":           "easy_bruising",
        "slow healing":            "slow_healing",
        "wounds dont heal":        "slow_healing",
        "numb":                    "numbness",
        "numbness":                "numbness",
        "tingling":                "tingling",
        "pins and needles":        "tingling",
        "shaking":                 "tremor",
        "trembling":               "tremor",
        "hand shaking":            "tremor",
        "stiff muscles":           "muscle_stiffness",
        "muscle stiffness":        "muscle_stiffness",
        "cant move properly":      "limited_movement",
        "hard to move":            "limited_movement",
        "swollen lymph nodes":     "swollen_lymph_nodes",
        "lumps in neck":           "swollen_lymph_nodes",
        "glands are swollen":      "swollen_lymph_nodes",
        "lump in neck":            "swollen_lymph_nodes",
        "swollen legs":            "leg_swelling",
        "legs are swollen":        "leg_swelling",
        "swollen ankles":          "swollen_ankles",
        "ankles are swollen":      "swollen_ankles",
        "swollen face":            "swelling",
        "face is swollen":         "swelling",
    }

    NEGATION_RE = re.compile(
        r"\b(no|not|never|without|don'?t|doesn'?t|didn'?t|isn'?t|"
        r"aren'?t|wasn'?t|weren'?t|can'?t|cannot|dont|doesnt|"
        r"never had|free of|deny|denies|absence of|havent|haven'?t)\b",
        re.IGNORECASE
    )
    CLAUSE_RE = re.compile(
        r"[,;.]|\b(but|however|although|though|yet|while)\b",
        re.IGNORECASE
    )

    def __init__(self, loader):
        # Build sorted synonym patterns (longest first for greedy match)
        self._syn_patterns = sorted(
            self.SYNONYMS.keys(),
            key=len, reverse=True
        )
        # Build symptom keyword patterns from dataset (longest first)
        self.patterns: List[Tuple[str, str]] = sorted(
            [(s.replace('_', ' '), s) for s in loader.all_symptoms],
            key=lambda x: len(x[0]),
            reverse=True
        )

    def _negated(self, text: str, pos: int) -> bool:
        pre   = text[:pos].lower()
        start = 0
        for m in self.CLAUSE_RE.finditer(pre):
            start = m.end()
        return bool(self.NEGATION_RE.search(pre[start:]))

    def extract(self, text: str) -> Tuple[Set[str], Set[str]]:
        """
        Extract symptoms from text using:
        1. Synonym map (natural language → symptom key)
        2. Direct dataset keyword matching
        Both with negation detection.
        """
        t_original = text
        t = re.sub(r"[^\w\s]", " ", text.lower())
        conf:  Set[str] = set()
        denied: Set[str] = set()

        # ── Pass 1: synonym matching ──────────────────────────────────────
        for phrase in self._syn_patterns:
            if phrase in t:
                pos = t.find(phrase)
                sym_key = self.SYNONYMS[phrase]
                if self._negated(t_original, pos):
                    denied.add(sym_key)
                else:
                    conf.add(sym_key)
                # Blank out matched phrase to avoid double-matching
                t = t.replace(phrase, ' ' * len(phrase), 1)

        # ── Pass 2: direct dataset keyword matching ───────────────────────
        for readable, key in self.patterns:
            if readable in t:
                pos = t.find(readable)
                if self._negated(t_original, pos):
                    denied.add(key)
                else:
                    conf.add(key)
                t = t.replace(readable, ' ' * len(readable), 1)

        return conf, denied


class ClinicalNERExtractor:
    """
    Bio_ClinicalBERT NER-based symptom extractor.

    WHY: Keyword matching only catches exact symptom names.
    A patient saying "crushing sensation in my chest that goes to my arm"
    would not trigger chest_pain or arm_pain with keyword matching.
    Bio_ClinicalBERT understands clinical descriptions and maps them
    to symptom entities, which we then match to dataset keys.

    HOW:
      1. Run Bio_ClinicalBERT NER on user text → clinical entities
      2. For each entity, find the closest matching dataset symptom key
         using substring and semantic similarity
      3. Apply negation detection on top (same as keyword extractor)
      4. Return confirmed + denied symptom sets

    DOWNLOAD: ~400MB, once only, cached to HuggingFace cache folder.
    NO RETRAINING of your DistilBERT classifier needed — ever.
    """

    NER_MODEL = "samrawal/bert-base-uncased_clinical-ner"

    # Map common NER entity labels to symptom search hints
    SYMPTOM_LABELS = {"SIGN_SYMPTOM", "DISEASE_DISORDER", "BIOLOGICAL_ATTRIBUTE"}

    NEGATION_RE = re.compile(
        r"\b(no|not|never|without|don'?t|doesn'?t|didn'?t|isn'?t|"
        r"aren'?t|wasn'?t|weren'?t|can'?t|cannot|deny|denies|"
        r"absence of|free of|havent|haven'?t|negative for)\b",
        re.IGNORECASE
    )
    CLAUSE_RE = re.compile(
        r"[,;.]|\b(but|however|although|though|yet|while)\b",
        re.IGNORECASE
    )

    def __init__(self, loader, fallback_extractor: SymptomExtractor):
        self.loader   = loader
        self.fallback = fallback_extractor
        self.ner_pipe = None
        self.ready    = False
        self._load_ner()

    def _load_ner(self):
        """Download (once) and load Bio_ClinicalBERT NER pipeline."""
        try:
            from transformers import pipeline as hf_pipeline, AutoTokenizer, AutoModelForTokenClassification
            print("  🔄 Loading ClinicalBERT NER model (downloads ~400MB on first run)...")
            self.ner_pipe = hf_pipeline(
                "ner",
                model=self.NER_MODEL,
                aggregation_strategy="simple",
                device=-1  # CPU
            )
            self.ready = True
            print("  ✅ ClinicalBERT NER ready — understands rich descriptions.")
        except Exception as e:
            print(f"  ⚠️  ClinicalNER unavailable ({e}). Using keyword fallback.")
            self.ready = False

    def _negated(self, text: str, pos: int) -> bool:
        pre   = text[:pos].lower()
        start = 0
        for m in self.CLAUSE_RE.finditer(pre):
            start = m.end()
        return bool(self.NEGATION_RE.search(pre[start:]))

    def _entity_to_symptom_key(self, entity_text: str) -> Optional[str]:
        """
        Map a NER entity string to the closest dataset symptom key.
        Strategy:
          1. Exact match after normalization
          2. Substring match (entity inside symptom or vice versa)
          3. Best partial word overlap
        """
        normalized = entity_text.lower().strip()
        normalized_key = normalized.replace(" ", "_")

        # 1. Exact match
        if normalized_key in self.loader.all_symptoms_set:
            return normalized_key

        # 2. Substring match — entity text contained in symptom key
        best_match = None
        best_score = 0
        entity_words = set(normalized.split())

        for sym in self.loader.all_symptoms:
            sym_words = set(sym.replace("_", " ").split())
            # Word overlap score
            overlap = len(entity_words & sym_words)
            if overlap > best_score:
                best_score = overlap
                best_match = sym

        # Only accept if at least half the entity words matched
        if best_score >= max(1, len(entity_words) // 2):
            return best_match

        return None

    def extract(self, text: str) -> Tuple[Set[str], Set[str]]:
        """
        Extract symptoms from rich natural language descriptions.
        Falls back to keyword extractor if NER unavailable or finds nothing.
        """
        if not self.ready:
            return self.fallback.extract(text)

        try:
            entities = self.ner_pipe(text)
        except Exception:
            return self.fallback.extract(text)

        conf:  Set[str] = set()
        denied: Set[str] = set()

        for ent in entities:
            # Only process symptom/sign/disease entities
            label = ent.get("entity_group", ent.get("entity", ""))
            if not any(sl in label.upper() for sl in ["SIGN", "SYMPTOM", "DISEASE", "PROBLEM", "FINDING"]):
                continue

            entity_text = ent.get("word", "")
            start_pos   = ent.get("start", 0)

            sym_key = self._entity_to_symptom_key(entity_text)
            if sym_key:
                if self._negated(text, start_pos):
                    denied.add(sym_key)
                else:
                    conf.add(sym_key)

        # If NER found nothing, fall back to keyword matching
        if not conf and not denied:
            return self.fallback.extract(text)

        return conf, denied


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — INTENT CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════

class IntentClassifier:
    YES_PATTERN = re.compile(
        r"^(yes|yeah|yep|yup|sure|correct|right|absolutely|definitely|"
        r"of course|indeed|true|affirmative|ya|yea|ye|aye|totally|"
        r"for sure|you bet|certainly|exactly|precisely|obviously|"
        r"i do|i did|i have|i think so|think so|pretty much|"
        r"more or less|kind of|sort of|i guess|i suppose|"
        r"mhm|mmhm|uh huh|uhuh|yah|yass|yus)\.?$",
        re.IGNORECASE
    )
    NO_PATTERN = re.compile(
        r"^(no|nope|nah|nah uh|nuh uh|nuh-uh|nuh|not really|never|"
        r"negative|incorrect|wrong|false|not at all|absolutely not|"
        r"definitely not|no way|no thanks|i don'?t|i haven'?t|"
        r"i didn'?t|not me|not that|none|neither|nor|"
        r"i don't think so|don't think so|doubt it|unlikely|"
        r"not quite|not exactly|hmm no|i wouldn'?t say so|"
        r"nah man|nope nope|nopee|nooo|noooo)\.?$",
        re.IGNORECASE
    )

    def classify(self, text: str) -> str:
        t       = text.strip()
        t_lower = t.lower()

        if re.search(r"\b(hello|hi|hey|greetings|howdy|sup|hiya)\b", t_lower):
            return "greeting"
        if re.search(r"\b(thanks?|thank you|thx|ty|cheers|appreciate)\b", t_lower):
            return "gratitude"
        if re.search(r"\b(help|what can you|how do (i|you)|commands)\b", t_lower):
            return "help"
        if re.search(r"\b(reset|restart|start over|new session|clear|again)\b", t_lower):
            return "reset"
        if re.search(r"\b(quit|exit|bye|goodbye|see ya|cya|later|done)\b", t_lower):
            return "quit"
        if self.YES_PATTERN.match(t):
            return "yes"
        if self.NO_PATTERN.match(t):
            return "no"
        if re.search(r"\b(yes|yeah|yep|yup|sure|absolutely|definitely)\b",
                     t_lower) and len(t.split()) <= 5:
            return "yes"
        if re.search(r"\b(no|nope|nah|not really|never)\b",
                     t_lower) and len(t.split()) <= 5:
            return "no"
        return "symptom_report"


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — EMERGENCY DETECTOR
# ═══════════════════════════════════════════════════════════════════════════════

class EmergencyDetector:
    """
    Emergency detector. Each rule is a single compiled regex pattern.
    No trailing pipes, no double-escape issues.
    """

    EMERGENCY_NUMBERS = (
        "\n\n📞 Emergency Numbers (Lebanon):"
        "\n   🚑 Ambulance / Civil Defense : 125"
        "\n   🔴 Red Cross                 : 140"
        "\n   🆘 General Emergency         : 112"
        "\n   ☎️  Mental Health (Embrace)   : 1564 (free, 24/7)"
        "\n   ☠️  Poison Control            : 1214"
    )

    # Each entry: (compiled_pattern, message)
    # Patterns use re.IGNORECASE via detect()
    RULES = []

    @classmethod
    def _build_rules(cls):
        import re as _re
        cls.RULES = [
            (
                _re.compile(
                    r"chest pain|heart attack|cardiac arrest|"
                    r"pain in (my )?chest|heart is (stopping|failing)|"
                    r"crushing (pain|feeling|pressure) in"
                ),
                "🚨 POSSIBLE HEART EMERGENCY\n"
                "• Sit or lie down — stop all activity\n"
                "• Chew aspirin (300mg) if not allergic\n"
                "• Do NOT drive yourself\n"
                "• Loosen tight clothing"
            ),
            (
                _re.compile(
                    r"face drooping|facial droop|slurred speech|"
                    r"sudden arm weakness|sudden weakness|"
                    r"cant speak|can.t speak|cant move|can.t move|"
                    r"stroke symptoms|thunderclap headache|"
                    r"arm going numb suddenly|sudden confusion"
                ),
                "🚨 POSSIBLE STROKE — Act FAST:\n"
                "  F — Face drooping on one side?\n"
                "  A — Arm weak or numb?\n"
                "  S — Speech slurred or strange?\n"
                "  T — TIME to call emergency NOW\n"
                "Every minute = 2 million brain cells lost."
            ),
            (
                _re.compile(
                    r"cant breathe|can.t breathe|cannot breathe|"
                    r"struggling to breathe|gasping for air|"
                    r"choking|no air|severe shortness of breath"
                ),
                "🚨 BREATHING EMERGENCY\n"
                "• Stay calm and sit upright\n"
                "• Loosen clothing around neck and chest\n"
                "• If asthmatic — use inhaler immediately"
            ),
            (
                _re.compile(
                    r"severe bleeding|bleeding wont stop|bleeding doesnt stop|"
                    r"blood spurting|blood gushing|uncontrolled bleeding"
                ),
                "🚨 SEVERE BLEEDING\n"
                "• Apply FIRM direct pressure with cloth\n"
                "• Do NOT remove — add more on top if soaked\n"
                "• Elevate limb above heart if possible"
            ),
            (
                _re.compile(
                    r"unconscious|unresponsive|collapsed|passed out|"
                    r"not breathing|wont wake up|won.t wake up"
                ),
                "🚨 UNCONSCIOUS PERSON\n"
                "• Check breathing — look, listen, feel\n"
                "• If not breathing: start CPR now\n"
                "  30 compressions + 2 rescue breaths\n"
                "• If breathing: recovery position\n"
                "• Do NOT leave them alone"
            ),
            (
                _re.compile(
                    r"overdose|took too many pills|took too many tablets|"
                    r"swallowed poison|swallowed chemicals|swallowed bleach"
                ),
                "🚨 POISONING / OVERDOSE\n"
                "• Do NOT induce vomiting unless told\n"
                "• Note: what was taken, how much, when\n"
                "• Bring medication container to hospital"
            ),
            (
                _re.compile(
                    r"throat closing|throat swelling|tongue swelling|"
                    r"anaphylaxis|anaphylactic|severe allergic reaction|"
                    r"lips swelling|lips are swelling"
                ),
                "🚨 ANAPHYLAXIS\n"
                "• Use EpiPen IMMEDIATELY if available\n"
                "• Inject into outer thigh\n"
                "• Lie flat with legs raised\n"
                "• Second EpiPen in 5-15 min if no improvement"
            ),
            (
                _re.compile(
                    r"broke my arm|broke my leg|broke my wrist|broke my ankle|"
                    r"broke my spine|broke my neck|bone sticking out|"
                    r"compound fracture|spinal injury|head trauma"
                ),
                "🚨 POSSIBLE FRACTURE / TRAUMA\n"
                "• Do NOT move the injured area\n"
                "• If spinal/neck: do NOT move the person\n"
                "• Apply ice wrapped in cloth"
            ),
            (
                _re.compile(
                    r"severe burn|chemical burn|electrical burn|"
                    r"burned badly|burned severely|on fire|caught fire"
                ),
                "🚨 SEVERE BURN\n"
                "• Cool under COLD running water — 20 minutes\n"
                "• Do NOT use ice, butter, or toothpaste\n"
                "• Cover loosely with clean cloth"
            ),
            (
                _re.compile(
                    r"diabetic emergency|diabetic coma|insulin shock|"
                    r"blood sugar very low|blood sugar very high|hypoglycemic shock"
                ),
                "🚨 DIABETIC EMERGENCY\n"
                "• If conscious + LOW sugar: give sugar now\n"
                "  (juice, glucose tablets, regular soda)\n"
                "• If unconscious: do NOT give food or drink"
            ),
            (
                _re.compile(
                    r"suicidal|want to die|kill myself|end my life|"
                    r"no reason to live|cant go on|can.t go on|"
                    r"hurting myself|self harm|cutting myself|"
                    r"dont want to be here|don.t want to be here|"
                    r"dont want to live|don.t want to live"
                ),
                "I\'m very concerned about your safety right now.\n\n"
                "Please reach out immediately:\n"
                "  🇱🇧 Embrace Lebanon: 1564 (free, 24/7)\n"
                "  International: findahelpline.com\n\n"
                "You are not alone. A real person is ready to help.\n"
                "If in immediate danger — call 112."
            ),
            (
                _re.compile(
                    r"^help$|^help me$|^please help$|^please help me$|^911$|"
                    r"call 911|call 112|call an ambulance|call emergency|send help|"
                    r"i need help now|i need help urgently|i need help immediately|"
                    r"somebody help|someone help me|"
                    r"feel like i am dying|feel like i'm dying|feel like im dying|"
                    r"i am dying|i think i am dying|i think i'm dying|"
                    r"feel like going to die|feel like i am going to die"
                ),
                "It sounds like you may need urgent help.\n\n"
                "Emergency Numbers:\n"
                "  🚑 Civil Defense (Ambulance) : 125\n"
                "  🔴 Red Cross                 : 140\n"
                "  🆘 General Emergency         : 112\n"
                "  ☎️  Mental Health (Embrace)   : 1564\n\n"
                "Can you describe your symptoms so I can help identify what\'s wrong?"
            ),
        ]

    def __init__(self):
        self._build_rules()

    def detect(self, text: str) -> Optional[str]:
        t = text.lower().strip()
        for pattern, message in self.RULES:
            if pattern.search(t):
                if message.startswith("🚨"):
                    return message + self.EMERGENCY_NUMBERS
                return message
        return None

class ActiveLearningLogger:
    """
    Logs cases where the model predicted incorrectly and triggers
    incremental fine-tuning when enough cases accumulate.

    HOW IT WORKS:
      1. After diagnosis is shown, chatbot asks: "Was this correct? (yes/no)"
      2. If NO → logs the full session (confirmed symptoms, denied symptoms,
         predicted disease, conversation context) to wrong_cases.json
      3. Every RETRAIN_THRESHOLD wrong cases → calls incremental_finetune()
         on the trainer — fine-tunes ONLY on wrong cases (~5-10 min)
      4. saved_model/ is updated → next session uses improved model

    RETRAIN_THRESHOLD: 10 cases by default. Lower = faster improvement,
    higher = more stable retraining. Adjust to your preference.
    """

    LOG_FILE          = "wrong_cases.json"
    RETRAIN_THRESHOLD = 10   # retrain every N wrong cases

    def __init__(self, trainer_obj, loader):
        self.trainer_obj = trainer_obj
        self.loader      = loader
        self.cases       = self._load()

    def _load(self) -> List[Dict]:
        if os.path.exists(self.LOG_FILE):
            try:
                with open(self.LOG_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                return []
        return []

    def _save(self):
        with open(self.LOG_FILE, "w") as f:
            json.dump(self.cases, f, indent=2)

    def log(self, confirmed: Set[str], denied: Set[str],
            predicted: str, context: List[str]):
        """
        Log a wrong prediction case.
        confirmed  — symptoms the user said YES to
        denied     — symptoms the user said NO to
        predicted  — what the model predicted (wrongly)
        context    — raw conversation turns
        """
        case = {
            "timestamp":  datetime.datetime.now().isoformat(),
            "confirmed":  list(confirmed),
            "denied":     list(denied),
            "predicted":  predicted,
            "context":    context,
            "corrected":  None,   # filled later if user provides correction
        }
        self.cases.append(case)
        self._save()
        print(f"\n  📝 Logged wrong case #{len(self.cases)} to {self.LOG_FILE}")

        # Trigger retraining when threshold reached
        if len(self.cases) % self.RETRAIN_THRESHOLD == 0:
            print(f"\n  🔄 {self.RETRAIN_THRESHOLD} wrong cases accumulated — starting incremental fine-tune...")
            self._retrain()

    def _retrain(self):
        """
        Incrementally fine-tune on wrong cases only.
        Loads current saved_model, trains on wrong cases, saves back.
        Much faster than full retrain — only wrong case samples used.
        """
        if not self.cases:
            return

        texts:  List[str] = []
        labels: List[int] = []

        for case in self.cases:
            confirmed = set(case.get("confirmed", []))
            # If user provided the correct disease, use it as label
            correct_disease = case.get("corrected")
            if correct_disease and correct_disease in self.loader.label_map:
                label = self.loader.label_map[correct_disease]
            else:
                # No correction — skip (we know prediction was wrong
                # but don't know what's right, so don't train on wrong label)
                continue

            # Build training text from confirmed symptoms
            sym_text = ", ".join(s.replace("_", " ") for s in confirmed)
            ctx_text = " ".join(case.get("context", []))

            templates = [
                f"I have {sym_text}",
                f"My symptoms are {sym_text}",
                f"I am experiencing {sym_text}",
                ctx_text,
            ]
            for t in templates:
                if t.strip():
                    texts.append(t)
                    labels.append(label)

        if not texts:
            print("  ℹ️  No corrected cases yet — skipping retrain.")
            print("     Tip: after a wrong diagnosis, type the correct disease name.")
            return

        print(f"  📊 Fine-tuning on {len(texts)} samples from {len(self.cases)} wrong cases...")
        self.trainer_obj.incremental_finetune(texts, labels)
        print("  ✅ Incremental fine-tune complete. Model updated.")

    def set_correction(self, predicted: str, correct: str):
        """
        Call this when the user provides the correct disease name.
        Updates the last logged wrong case with the correction.
        """
        if not self.cases:
            return
        last = self.cases[-1]
        if last.get("predicted") == predicted and last.get("corrected") is None:
            last["corrected"] = correct
            self._save()
            print(f"  ✅ Correction recorded: {predicted} → {correct}")

    @property
    def total_logged(self) -> int:
        return len(self.cases)

    @property
    def next_retrain_in(self) -> int:
        remainder = len(self.cases) % self.RETRAIN_THRESHOLD
        return self.RETRAIN_THRESHOLD - remainder if remainder else 0


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — MAIN CHATBOT
# ═══════════════════════════════════════════════════════════════════════════════

class MedicalChatbot:
    CONFIDENCE_THRESHOLD = 0.80 #this is the confidence threshold for making a diagnosis. If the top candidate's score is below this, the bot will ask more questions instead of giving a diagnosis.
    ABSOLUTE_MAX_Q       = 20 #this is the absolute maximum number of questions the bot will ask before giving a diagnosis, regardless of confidence. This prevents infinite questioning loops.
    OVERLAP_WEIGHT       = 0.50 #this is the weight given to the overlap score when calculating the final score for each disease candidate. The BERT score will have a weight of (1 - OVERLAP_WEIGHT).
    BERT_WEIGHT          = 0.50 #this is the weight given to the BERT score when calculating the final score for each disease candidate. The overlap score will have a weight of (1 - BERT_WEIGHT).

    # How many top candidates the information-gain algo considers
    # Engine used 20 — keeping same value
    MAX_CANDIDATES       = 20

    # Minimum score to stay in candidate pool (% of top score)
    CANDIDATE_THRESHOLD  = 0.30

    DISCLAIMER = (
        "\n─────────────────────────────────────────\n"
        "⚠️  This is not a medical diagnosis.\n"
        "Always consult a qualified healthcare professional."
    )

    def __init__(self, dataset_path: str = "data/medical_dataset.json",
                 retrain: bool = False):
        print("\n🩺  MEDICAL AI — Fine-Tuned DistilBERT + Information Gain")
        print("=" * 57)

        self.loader      = DatasetLoader(dataset_path)
        self.trainer_obj = MedicalModelTrainer(
            num_labels=len(self.loader.disease_names)
        )
        model_ready = False

        if not retrain:
            model_ready = self.trainer_obj.load()

        if not model_ready or retrain:
            print("\n  📝 Generating training data...")
            gen = TrainingDataGenerator(self.loader)
            texts, labels = gen.generate()
            print(f"\n  🤖 Fine-tuning distilbert-base-uncased...")
            success = self.trainer_obj.train(texts, labels)
            if not success:
                print("  ⚠️  Training failed.")

        self.intent    = IntentClassifier()
        self.emergency = EmergencyDetector()

        # ── NER extractor ────────────────────────────────────────────
        # ClinicalNERExtractor downloads Bio_ClinicalBERT once (~400MB),
        # then caches locally — no retraining of your classifier needed.
        # Falls back to keyword SymptomExtractor automatically if unavailable.
        keyword_extractor = SymptomExtractor(self.loader)
        self.extractor    = ClinicalNERExtractor(self.loader, keyword_extractor)

        # ── Active learning ──────────────────────────────────────────
        # Logs wrong diagnoses, triggers incremental fine-tune every 10 cases.
        self.al_logger = ActiveLearningLogger(self.trainer_obj, self.loader)

        self._reset()
        self.active         = True
        self.last_diagnosis = None   # tracks last diagnosis for feedback

        ner_status = "Bio_ClinicalBERT NER ✓" if self.extractor.ready else "Keyword fallback"
        print(f"\n✅ Chatbot ready!")
        print(f"   Diseases        : {len(self.loader.disease_names)}")
        print(f"   Symptoms        : {len(self.loader.all_symptoms)}")
        print(f"   Symptom extract : {ner_status}")
        print(f"   Questioning     : information gain across top {self.MAX_CANDIDATES} candidates")
        print(f"   Never repeats   : global asked-symptom tracking ✓")
        print(f"   Confidence goal : {self.CONFIDENCE_THRESHOLD:.0%}")
        print(f"   Active learning : wrong_cases.json | retrain every {self.al_logger.RETRAIN_THRESHOLD} cases\n")

    # ── Session reset ─────────────────────────────────────────────────────────

    def _reset(self):
        self.confirmed:        Set[str]      = set()
        self.denied:           Set[str]      = set()
        self.pending_sym:      Optional[str] = None
        self.q_count:          int           = 0
        self.full_context:     List[str]     = []
        self.asked_symptoms:   Set[str]      = set()
        # Active learning state
        self.awaiting_feedback: bool         = False
        self.awaiting_correction: bool       = False

    # ── Overlap score ─────────────────────────────────────────────

    def _overlap_score(self, disease: Dict) -> float:
        """
        Improved overlap scoring with stronger rarity bonuses.
        Rare symptoms (unique to few diseases) carry much more weight
        since they are diagnostically decisive.
        """
        d_syms  = set(disease.get('symptoms', []))
        overlap = self.confirmed & d_syms
        if not overlap and not (self.denied & d_syms):
            return 0.0

        base    = len(overlap) / max(len(d_syms), 1)
        bonus   = sum(
            0.40 if self.loader.symptom_rarity[s] == 1 else
            0.25 if self.loader.symptom_rarity[s] <= 3 else
            0.15 if self.loader.symptom_rarity[s] <= 10 else
            0.05
            for s in overlap
        )
        penalty = len(self.denied & d_syms) * 0.30
        return max(0.0, min(
            (base + bonus - penalty) * disease.get('weight', 1.0), 1.0
        ))


    # ── Prediction ────────────────────────────────────────────────

    def _predict(self, user_text: str) -> List[Dict]:
        """
        Improved prediction with BERT rank normalization.

        Problem: With 547 classes, softmax spreads probability thin.
        BERT rarely exceeds 15-20% for any single class, making the
        raw score useless in a 60/40 blend.

        Fix: Normalize BERT score by rank. Rank-1 gets a 5x boost,
        rank-2 gets 3.5x, rank-3 gets 2x, rest get 1x. This converts
        "BERT thinks this is most likely" into a usable 0-1 signal
        regardless of how many classes exist.
        """
        context_parts = [user_text]
        if self.confirmed:
            context_parts.append(
                "I have: " +
                ", ".join(s.replace('_', ' ') for s in self.confirmed)
            )
        if self.denied:
            context_parts.append(
                "I do not have: " +
                ", ".join(s.replace('_', ' ') for s in self.denied)
            )
        full_context = ". ".join(context_parts)

        raw = self.trainer_obj.predict(
            full_context,
            top_k=len(self.loader.disease_names)
        )

        # Build rank-aware BERT scores
        # raw is sorted by probability descending — index 0 = rank 1
        # Softer boost — prevents rank-1 always hitting 1.0 ceiling.
        # With 547 classes, rank-1 softmax is typically 0.05-0.25.
        # × 2.5 gives 0.12-0.62 range — meaningful signal, not always 100%.
        RANK_BOOST = {0: 2.5, 1: 1.8, 2: 1.3, 3: 1.1, 4: 1.05}
        bert_normalized: Dict[int, float] = {}
        for rank, (idx, prob) in enumerate(raw):
            boost = RANK_BOOST.get(rank, 1.0)
            bert_normalized[idx] = min(prob * boost, 1.0)

        # Check override rules — if a decisive symptom combo is confirmed,
        # the overridden disease gets confidence = 1.0 regardless of BERT
        override_name = self.loader._apply_overrides(self.confirmed)

        results = []
        for i, disease in enumerate(self.loader.diseases):
            bert_score    = bert_normalized.get(i, 0.0)
            overlap_score = self._overlap_score(disease)

            # Override: add a strong boost to the overridden disease
            # but do NOT force to 1.0 — that looks fake and hides uncertainty.
            # The boost ensures it ranks first without faking 100%.
            if override_name and disease["disease"] == override_name:
                combined = min(
                    (self.BERT_WEIGHT * bert_score +
                     self.OVERLAP_WEIGHT * overlap_score) + 0.35, 0.97
                )
            else:
                combined = (self.BERT_WEIGHT    * bert_score +
                            self.OVERLAP_WEIGHT * overlap_score)

            if combined > 0.02:
                results.append({
                    "disease":       disease,
                    # Cap at 97% — a medical tool should never claim 100% certainty
                    "confidence":    round(min(combined, 0.97), 4),
                    "bert_score":    round(min(bert_score, 0.97), 4),
                    "overlap_score": round(min(overlap_score, 0.97), 4),
                })

        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results


    # ── Diagnosis formatter ───────────────────────────────────────

    def _format_diagnosis(self, results: List[Dict]) -> str:
        top     = results[0]
        disease = top["disease"]
        conf    = top["confidence"]
        name    = disease["disease"]

        lines = ["\n📋  DIAGNOSIS", "─" * 42]
        lines += [
            f"Condition      : {name}",
            f"Confidence     : {conf:.1%}",
            f"  • Model score  : {top['bert_score']:.1%}",
            f"  • Symptom match: {top['overlap_score']:.1%}",
            f"Questions asked: {self.q_count}",
        ]
        if self.confirmed:
            lines.append(
                "Confirmed      : " +
                ", ".join(s.replace('_', ' ') for s in self.confirmed)
            )
        if self.denied:
            lines.append(
                "Ruled out      : " +
                ", ".join(s.replace('_', ' ') for s in self.denied)
            )

        desc = disease.get('description', '')
        if desc:
            lines += [f"\n📖  {name}:", f"    {desc}"]

        precs = disease.get('precautions', [])
        if precs:
            lines.append("\n✅  What to do:")
            for p in precs:
                lines.append(f"    • {p}")

        alts = [r for r in results[1:4] if r["confidence"] > 0.08]
        if alts:
            lines.append("\n🔍  Other possibilities:")
            for r in alts:
                lines.append(
                    f"    • {r['disease']['disease']} ({r['confidence']:.1%})"
                )

        lines.append(self.DISCLAIMER)
        lines.append("\n─────────────────────────────────────────")
        lines.append("Was this diagnosis correct? (yes / no)")
        lines.append("Your feedback improves the AI automatically.")

        # Store for active learning
        self.last_diagnosis    = results[0]["disease"]["disease"]
        self.awaiting_feedback = True

        return "\n".join(lines)

    # ── Follow-up formatter ──────────────────────────────────────────

    def _format_followup(self, results: List[Dict]) -> str:
        """

        Steps:
          1. score_diseases() ranks all diseases by confirmed/denied symptoms
          2. Prune to top candidates (≥30% of top score, max 20)
          3. best_next_symptom() finds symptom with highest entropy split
             across all candidates — never picks an already-asked symptom
          4. Adds chosen symptom to self.asked_symptoms
        """
        top_name = results[0]["disease"]["disease"]
        conf     = results[0]["confidence"]

        #  Score all diseases with current confirmed/denied
        scored_candidates = self.loader.score_diseases(
            self.confirmed, self.denied
        )

        #  Prune: keep only diseases scoring ≥30% of top score
        if scored_candidates:
            top_score = scored_candidates[0][0]
            min_score = max(top_score * self.CANDIDATE_THRESHOLD, 1.0)
            candidates = [
                (s, d) for s, d in scored_candidates
                if s >= min_score
            ][:self.MAX_CANDIDATES]
        else:
            candidates = []

        #  Information-gain question selection
        # Pass self.asked_symptoms so it never repeats a question
        next_sym = self.loader.best_next_symptom(
            confirmed  = self.confirmed,
            ruled_out  = self.denied,
            asked      = self.asked_symptoms,   # ← global never-repeat tracker
            candidates = candidates
        )

        if not next_sym:
            # No more questions available — but guards may not be satisfied yet.
            # Ask user to describe more rather than showing a bad diagnosis.
            if (len(self.confirmed) < 3 or
                    results[0]["overlap_score"] == 0.0 or
                    results[0]["confidence"] < self.CONFIDENCE_THRESHOLD):
                return (
                    "I need more information to narrow this down.\n"
                    "Could you describe your symptoms in more detail?\n"
                    "For example: 'I also have a fever' or 'my chest hurts'"
                )
            return self._format_diagnosis(results)

        # Record as asked so it's never asked again
        self.asked_symptoms.add(next_sym)
        self.pending_sym = next_sym
        self.q_count    += 1

        question = self.loader.symptom_questions[next_sym]

        # Show how many candidates remain for transparency
        n_candidates = len(candidates)

        return (
            f"Leaning towards **{top_name}** "
            f"({conf:.1%} confident — need {self.CONFIDENCE_THRESHOLD:.0%}).\n"
            f"Narrowing from {n_candidates} possible condition(s).\n\n"
            f"Q{self.q_count}: {question} (yes / no)"
        )

    # ── Main process────────────────────────────────────────

    def process(self, raw: str) -> str:
        text   = raw.strip()
        if not text:
            return "Please describe your symptoms."

        # ── EMERGENCY: absolute first check — before intent, feedback, everything ──
        # If user types emergency phrase at ANY point (even mid-feedback),
        # drop everything and show emergency immediately.
        emergency = self.emergency.detect(text)
        if emergency:
            self._reset()
            return emergency

        intent = self.intent.classify(text)

        # ── Active learning: handle correction input ──────────────────────
        # User is providing the correct disease name after saying "no"
        if self.awaiting_correction:
            self.awaiting_correction = False
            correct = text.strip().lower()

            if correct in ("skip", "s", "idk", "i don't know", "not sure", "unsure"):
                self._reset()
                return "Okay, skipped. Type anything to start a new assessment."

            # ── Fuzzy disease matching ─────────────────────────────────────
            # Handles: "flu" → "Influenza (Flu)"
            #          "heart attack" → "Heart Attack"
            #          "i think it was the flu" → "Influenza (Flu)"
            #          "covid" → "COVID-19"
            #          "sugar problem" → "Type 2 Diabetes"
            # Strategy:
            #   1. Exact substring match (case-insensitive)
            #   2. Word overlap score — pick disease with most words in common
            #   3. Common alias map for very short inputs

            ALIASES = {
                "flu": "Influenza (Flu)",
                "influenza": "Influenza (Flu)",
                "covid": "COVID-19",
                "covid 19": "COVID-19",
                "corona": "COVID-19",
                "coronavirus": "COVID-19",
                "heart attack": "Heart Attack",
                "mi": "Heart Attack",
                "stroke": "Stroke",
                "mini stroke": "TIA (Mini Stroke)",
                "tia": "TIA (Mini Stroke)",
                "diabetes": "Type 2 Diabetes",
                "sugar": "Type 2 Diabetes",
                "high sugar": "Type 2 Diabetes",
                "low sugar": "Hypoglycemia",
                "blood pressure": "Hypertension",
                "high blood pressure": "Hypertension",
                "anxiety": "Anxiety Disorder",
                "panic": "Panic Attack",
                "depression": "Depression",
                "adhd": "Attention Deficit Hyperactivity Disorder (ADHD)",
                "autism": "Autism Spectrum Disorder (ASD)",
                "asd": "Autism Spectrum Disorder (ASD)",
                "asthma": "Asthma",
                "pneumonia": "Pneumonia",
                "appendicitis": "Appendicitis",
                "migraine": "Migraine",
                "kidney stone": "Kidney Stones",
                "kidney stones": "Kidney Stones",
                "uti": "Urinary Tract Infection",
                "gerd": "GERD",
                "acid reflux": "GERD",
                "heartburn": "GERD",
                "cold": "Common Cold",
                "common cold": "Common Cold",
                "tb": "Tuberculosis",
                "sepsis": "Sepsis",
                "anemia": "Anemia",
                "hiv": "HIV",
                "aids": "HIV",
                "lupus": "Lupus",
                "ms": "Multiple Sclerosis",
                "parkinsons": "Parkinson's Disease",
                "alzheimers": "Alzheimer's Disease",
                "ibs": "Irritable Bowel Syndrome",
                "copd": "Chronic Obstructive Pulmonary Disease (COPD)",
                "pcos": "PCOS",
                "pe": "Pulmonary Embolism",
                "dvt": "Deep Vein Thrombosis",
                "afib": "Atrial Fibrillation",
            }

            # 1. Check alias map first
            best = ALIASES.get(correct)

            # 2. Exact substring match
            if not best:
                substring_matches = [d for d in self.loader.disease_names
                                     if correct in d.lower()]
                if substring_matches:
                    best = substring_matches[0]

            # 3. Word overlap scoring — most flexible
            if not best:
                correct_words = set(correct.split())
                best_score = 0
                for d in self.loader.disease_names:
                    d_words = set(d.lower().replace("(", "").replace(")", "").split())
                    score = len(correct_words & d_words)
                    if score > best_score:
                        best_score = score
                        best = d
                # Only accept if at least 1 word matched
                if best_score == 0:
                    best = None

            if best:
                self.al_logger.set_correction(self.last_diagnosis, best)
                self._reset()
                return (
                    f"✅ Got it — logged as: {best}\n"
                    f"Wrong cases: {self.al_logger.total_logged} | "
                    f"Next retrain in: {self.al_logger.next_retrain_in} cases\n\n"
                    "Type anything to start a new assessment."
                )
            else:
                self._reset()
                return (
                    f"I couldn't match '{text.strip()}' to any disease in my database.\n"
                    "Skipping correction. Type anything to start a new assessment."
                )

        # ── Active learning: handle yes/no feedback after diagnosis ───────
        if self.awaiting_feedback:
            self.awaiting_feedback = False
            if intent == "yes":
                self._reset()
                return (
                    "✅ Great! Glad the diagnosis was helpful.\n"
                    "Type anything to start a new assessment."
                )
            elif intent == "no":
                # Log wrong case
                self.al_logger.log(
                    confirmed  = set(self.confirmed),
                    denied     = set(self.denied),
                    predicted  = self.last_diagnosis,
                    context    = list(self.full_context)
                )
                self.awaiting_correction = True
                return (
                    f"❌ Thanks for the feedback — logged for learning.\n"
                    f"   Wrong cases: {self.al_logger.total_logged} | "
                    f"   Next retrain in: {self.al_logger.next_retrain_in} cases\n\n"
                    "What was the correct diagnosis? (type disease name, or 'skip')"
                )
            else:
                # Not a clear yes/no — skip feedback, reset
                self._reset()
                return "Okay! Type anything to start a new assessment."

        if intent == "quit":
            self.active = False
            return "Goodbye! Take care 👋"
        if intent == "reset":
            self._reset()
            return "🔄 Reset. What symptoms are you experiencing?"
        if intent == "greeting":
            return random.choice([
                "Hello! 👋 How are you feeling? Describe your symptoms.",
                "Hi! Tell me what's wrong and I'll help identify it.",
                "Hey! What symptoms are you experiencing?",
            ])
        if intent == "gratitude":
            return "You're welcome. Type 'reset' for a new assessment."
        if intent == "help":
            return (
                "📋  Medical AI Help\n\n"
                "Describe how you feel — any way you want.\n\n"
                "Answer follow-up questions: yes / no / nuh uh / nope\n\n"
                "Questioning: information gain across all candidates\n"
                "Never repeats the same question.\n"
                f"Model: distilbert-base-uncased (fine-tuned)\n"
                f"Diseases: {len(self.loader.disease_names)}\n\n"
                "Commands: reset | help | quit"
            )

        # Handle pending yes/no answer
        if self.pending_sym:
            if intent == "yes":
                self.confirmed.add(self.pending_sym)
            elif intent == "no":
                self.denied.add(self.pending_sym)
            else:
                new_c, new_d = self.extractor.extract(text)
                self.confirmed |= new_c - self.denied
                self.denied    |= new_d
            self.pending_sym = None

        # Extract symptoms from this message
        new_c, new_d = self.extractor.extract(text)
        self.confirmed |= new_c - self.denied
        self.denied    |= new_d

        # Mark extracted symptoms as asked so we never re-ask them
        self.asked_symptoms |= new_c | new_d
        # Also mark denied symptoms as asked
        self.asked_symptoms |= self.denied

        self.full_context.append(text)
        user_context = " ".join(self.full_context[-5:])

        # ── Guard: no symptoms detected — ask questions, NEVER diagnose ────
        # This fires when user input has no recognisable symptom keywords.
        # We ask questions to build up confirmed symptoms before predicting.
        if not self.confirmed:
            all_candidates = [(1.0, d) for d in self.loader.diseases]
            next_sym = self.loader.best_next_symptom(
                confirmed  = self.confirmed,
                ruled_out  = self.denied,
                asked      = self.asked_symptoms,
                candidates = all_candidates[:self.MAX_CANDIDATES]
            )
            if next_sym:
                self.asked_symptoms.add(next_sym)
                self.pending_sym = next_sym
                self.q_count    += 1
                question = self.loader.symptom_questions[next_sym]
                return (
                    "I didn't catch specific symptoms from that — "
                    "let me ask you a few questions.\n\n"
                    f"Q{self.q_count}: {question} (yes / no)"
                )
            return (
                "Could you describe your symptoms in more detail?\n"
                "For example: 'I have a headache and fever'"
            )

        results = self._predict(user_context)

        if not results:
            return "I need more information. Can you describe your symptoms differently?"

        top_conf = results[0]["confidence"]

        # ── Diagnosis guards — ALL must pass ──────────────────────────────
        # G1: at least 3 confirmed symptoms required
        if len(self.confirmed) < 3:
            return self._format_followup(results)

        # G2: at least 2 questions asked — never diagnose on first answer
        if self.q_count < 2:
            return self._format_followup(results)

        # G3: overlap must be non-zero — disease must actually match symptoms
        if results[0]["overlap_score"] == 0.0:
            return self._format_followup(results)

        # G4: confidence >= 80% OR hit question limit
        if top_conf >= self.CONFIDENCE_THRESHOLD or self.q_count >= self.ABSOLUTE_MAX_Q:
            return self._format_diagnosis(results)

        return self._format_followup(results)

    # ── Run loop──────────────────────────────────────────────────

    def run(self):
        print("=" * 57)
        print("🩺   MEDICAL AI — DistilBERT + Information Gain")
        print("=" * 57)
        print("Describe your symptoms in any way.")
        print("Questions use information gain — never repeats.")
        print(f"Asks until {self.CONFIDENCE_THRESHOLD:.0%} confident.")
        print("Type 'help' | 'reset' | 'quit'\n")
        print("─" * 57)

        while self.active:
            try:
                user_input = input("\n👤  You: ").strip()
                if not user_input:
                    continue
                response = self.process(user_input)
                print(f"\n🩺  AI: {response}\n")
            except KeyboardInterrupt:
                print("\n\nGoodbye! 👋")
                break
            except Exception as e:
                import traceback
                print(f"\n⚠️  Error: {e}")
                traceback.print_exc()
                print("Type 'reset' to restart.")


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Set retrain=True only when you want to retrain from scratch
    # (e.g. after adding new diseases to the dataset)
    # Active learning retraining happens automatically — no flag needed.
    chatbot = MedicalChatbot(
        dataset_path="data/medical_dataset.json",
        retrain=False
    )
    chatbot.run()