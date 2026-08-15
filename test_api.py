import requests

url = "http://localhost:8000/analyze"

payload = {
    "text": (
        "Furthermore, community service has always been an integral part of my personal growth. "
        "In conclusion, working at the local shelter taught me leadership and empathy. "
        "Every single day, I strived to make a meaningful contribution to society."
    )
}

try:
    response = requests.post(url, json=payload)
    if response.status_code == 200:
        data = response.json()
        print("=== RESPONSE RECEIVED ===")
        print(f"Average Perplexity:   {data['summary']['avg_perplexity']}")
        print(f"Global Burstiness:    {data['summary']['burstiness']}")
        print(f"Flagged Sentences:    {data['summary']['flagged_sentences']}/{data['summary']['total_sentences']}\n")
        
        for sentence in data['sentences']:
            status = "🚨 FLAGGED" if sentence['flagged'] else "✅ PASSED"
            ai_pct = int(sentence.get('ai_probability', 0) * 100)
            print(f"[{status}] (AI Prob: {ai_pct}%, PPL: {sentence['perplexity']}, Top-10: {int(sentence['top_10_ratio']*100)}%)")
            print(f"Text: \"{sentence['text']}\"")
            print(f"Reason: {sentence['reason']}\n")
    else:
        print(f"Error {response.status_code}: {response.text}")

except requests.exceptions.ConnectionError:
    print("Could not connect to FastAPI server. Make sure `uvicorn main:app --port 8000` is running.")
