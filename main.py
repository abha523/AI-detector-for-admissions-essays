import math
import re
import torch
import nltk
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.tokenize import sent_tokenize

app = FastAPI(title="AI Essay Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_NAME = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

try:
    classifier = joblib.load("ai_detector_clf.joblib")
    print("✅ Loaded trained Scikit-Learn classifier artifact.")
except Exception as e:
    print(f"⚠️ Warning: Classifier not loaded ({e}). Make sure train_model.py was run.")
    classifier = None

class EssayRequest(BaseModel):
    text: str

def preprocess_text(text: str) -> str:
    cleaned = re.sub(r'\[.*?\]', 'Computer Science', text)
    cleaned = re.sub(r'^(Subject:|[A-Za-z\s]+:(?!\d)|Respected\s+Sir/Madam|Dear\s+\w+|Yours\s+faithfully).*?\n',
                     '', cleaned, flags=re.MULTILINE | re.IGNORECASE)
    return cleaned.strip()

def evaluate_sentence(sentence: str):
    inputs = tokenizer(sentence, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    if input_ids.shape[1] < 4:
        return {"perplexity": 0.0, "top_10_ratio": 0.0, "token_count": input_ids.shape[1]}

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss.item()
        perplexity = math.exp(loss) if loss < 15 else 999.0

        logits = outputs.logits
        shift_logits = logits[:, :-1, :].squeeze(0)
        shift_labels = input_ids[:, 1:].squeeze(0)

        top_10_count = sum(
            1 for logit, label in zip(shift_logits, shift_labels)
            if label in torch.topk(logit, 10).indices
        )
        top_10_ratio = top_10_count / len(shift_labels) if len(shift_labels) > 0 else 0.0

    return {
        "perplexity": round(perplexity, 2),
        "top_10_ratio": round(top_10_ratio, 2),
        "token_count": input_ids.shape[1]
    }

@app.post("/analyze")
def analyze_essay(payload: EssayRequest):
    raw_text = payload.text.strip()

    if not raw_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if len(raw_text.split()) < 10:
        raise HTTPException(
            status_code=400,
            detail="Input text is too short for reliable analysis (minimum 10 words required)."
        )

    text = preprocess_text(raw_text)
    sentences = sent_tokenize(text)
    if len(sentences) > 100:
        sentences = sentences[:100]

    metrics_list = []
    ppl_list = []

    for s in sentences:
        m = evaluate_sentence(s)
        metrics_list.append(m)
        if m["perplexity"] > 0:
            ppl_list.append(m["perplexity"])

    if len(ppl_list) > 1:
        mean_ppl = sum(ppl_list) / len(ppl_list)
        variance = sum((x - mean_ppl) ** 2 for x in ppl_list) / len(ppl_list)
        burstiness = (math.sqrt(variance) / mean_ppl) if mean_ppl > 0 else 0.0
    else:
        mean_ppl = ppl_list[0] if ppl_list else 0.0
        burstiness = 0.0

    # Mild dampener to avoid killing AI probabilities too aggressively
    if burstiness > 1.20:
        burstiness_dampener = 0.90
    elif burstiness > 0.80:
        burstiness_dampener = 0.80
    else:
        burstiness_dampener = 1.0

    annotated = []
    for idx, (s, metrics) in enumerate(zip(sentences, metrics_list)):
        ppl = metrics["perplexity"]
        top10 = metrics["top_10_ratio"]
        token_count = metrics["token_count"]

        if classifier is not None and ppl > 0:
            feature_vector = np.array([[ppl, top10, burstiness, token_count]])
            raw_ai_prob = float(classifier.predict_proba(feature_vector)[0][1])

            # Slightly boost sensitivity (+10% floor shift) and apply dampener
            ai_prob = min(1.0, (raw_ai_prob * 1.10) * burstiness_dampener)
        else:
            ai_prob = 0.85 if (ppl < 55.0 and top10 > 0.65) else 0.15

        # Lowered decision threshold to 0.50 to make flagging more sensitive
        is_flagged = ai_prob > 0.50

        reasons = []
        if is_flagged:
            reasons.append(f"Classifier assigned {int(ai_prob * 100)}% AI Confidence")
            if ppl < 50.0:
                reasons.append("Low entropic variation (PPL < 50)")
            if top10 > 0.60:
                reasons.append(f"{int(top10 * 100)}% tokens matched model top choices")
        else:
            reasons.append(f"Natural human cadence ({int((1 - ai_prob) * 100)}% human confidence)")

        annotated.append({
            "id": idx,
            "text": s,
            "perplexity": ppl,
            "top_10_ratio": top10,
            "ai_probability": round(ai_prob, 2),
            "flagged": is_flagged,
            "reason": " | ".join(reasons)
        })

    # Calculate overall document verdict metrics
    total_sents = len(sentences)
    flagged_count = sum(1 for item in annotated if item["flagged"])
    flagged_ratio = flagged_count / total_sents if total_sents > 0 else 0.0

    if flagged_ratio < 0.25 and mean_ppl > 55.0:
        verdict_label = "Human Written"
        verdict_category = "Human"
        verdict_color = "#22c55e"
        verdict_explanation = "Document displays high structural entropy, dynamic sentence length variation (burstiness), and complex vocabulary choices."
        verdict_confidence = int((1.0 - flagged_ratio) * 100)
    elif flagged_ratio > 0.50 or mean_ppl < 45.0:
        verdict_label = "AI Generated"
        verdict_category = "AI"
        verdict_color = "#ef4444"
        verdict_explanation = "Document exhibits low perplexity boundaries, uniform cadence, and predictable token choices characteristic of large language models."
        verdict_confidence = int(flagged_ratio * 100)
    else:
        verdict_label = "Grey Area / Mixed"
        verdict_category = "Grey"
        verdict_color = "#f59e0b"
        verdict_explanation = "Document exhibits mixed characteristics with both natural human fluctuations and machine-like predictability patterns."
        verdict_confidence = int(50 + abs(flagged_ratio - 0.5) * 100)

    return {
        "summary": {
            "avg_perplexity": round(mean_ppl, 2),
            "burstiness": round(burstiness, 2),
            "total_sentences": total_sents,
            "flagged_sentences": flagged_count
        },
        "final_verdict": {
            "label": verdict_label,
            "category": verdict_category,
            "color": verdict_color,
            "explanation": verdict_explanation,
            "confidence": min(100, max(50, verdict_confidence))
        },
        "guidelines": {
            "perplexity_rule": "Perplexity < 45 indicates predictable AI-like phrasing; > 80 indicates natural human structural entropy.",
            "burstiness_rule": "Burstiness < 0.60 signals uniform length/cadence (AI characteristic); > 0.90 signals varied human sentence structure.",
            "fuzzy_logic_note": "Probabilistic assessment only. Statistical classifiers calculate pattern likelihoods rather than absolute ground truth."
        },
        "sentences": annotated
    }
