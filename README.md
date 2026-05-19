🩺 Medical AI Diagnostic Chatbot — NLP Project V3

A conversational medical chatbot that predicts diseases from natural language symptom descriptions.
Built on a fine-tuned DistilBERT model trained on a custom dataset of 547 diseases across 14 clinical
categories. Uses information-gain questioning to minimize uncertainty per turn, a 200+ synonym map +
Bio_ClinicalBERT NER for 3-layer language understanding, and 12 compiled emergency pattern categories
that fire before any prediction. Includes active learning — the model improves automatically from
corrected diagnoses.

Key features:
- 547 diseases · 1,575 symptoms · 14 clinical categories
- Zero question repetition via global session tracking
- Emergency override system (12 categories, fires first — always)
- 4 hard diagnosis guards preventing premature or low-confidence outputs
- Active learning loop: 10 corrections → automatic incremental fine-tune
- 97% confidence cap — a medical tool never claims certainty