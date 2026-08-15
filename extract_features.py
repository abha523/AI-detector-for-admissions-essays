import pandas as pd
import numpy as np
import torch
import math
import nltk
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.tokenize import sent_tokenize

MODEL_NAME = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Using device: {device}")

def extract_passage_features(text: str):
    sentences = [s for s in sent_tokenize(text) if len(s.split()) > 3]
    if not sentences:
        return None
    
    ppl_list = []
    top10_list = []
    token_counts = []

    for sentence in sentences:
        inputs = tokenizer(sentence, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]
        seq_len = input_ids.shape[1]
        
        if seq_len < 4:
            continue

        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)
            loss = outputs.loss.item()
            ppl = math.exp(loss) if loss < 15 else 999.0
            
            logits = outputs.logits
            shift_logits = logits[:, :-1, :].squeeze(0)
            shift_labels = input_ids[:, 1:].squeeze(0)
            
            top_10_count = sum(
                1 for logit, label in zip(shift_logits, shift_labels)
                if label in torch.topk(logit, 10).indices
            )
            top10_ratio = top_10_count / len(shift_labels) if len(shift_labels) > 0 else 0.0

        ppl_list.append(ppl)
        top10_list.append(top10_ratio)
        token_counts.append(seq_len)

    if not ppl_list:
        return None

    avg_ppl = sum(ppl_list) / len(ppl_list)
    avg_top10 = sum(top10_list) / len(top10_list)
    avg_tokens = sum(token_counts) / len(token_counts)

    if len(ppl_list) > 1:
        variance = sum((x - avg_ppl) ** 2 for x in ppl_list) / len(ppl_list)
        burstiness = math.sqrt(variance) / avg_ppl if avg_ppl > 0 else 0.0
    else:
        burstiness = 0.0

    return [avg_ppl, avg_top10, burstiness, avg_tokens]

def main():
    print("Extracting features from dataset using local GPU...")
    df = pd.read_csv("data/dataset.csv")
    
    X, y = [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        feats = extract_passage_features(str(row['text']))
        if feats is not None:
            X.append(feats)
            y.append(int(row['label']))

    np.savez("data/features.npz", X=np.array(X), y=np.array(y))
    print("✅ Feature extraction complete! Saved matrix to data/features.npz")

if __name__ == "__main__":
    main()
