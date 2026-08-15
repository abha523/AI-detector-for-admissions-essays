import json
import urllib.request

API_URL = "http://localhost:8000/analyze"

# Test samples across 3 categories
SAMPLES = {
    "human": [
        "When I was twelve, my grandfather gave me an broken analog radio. I spent weeks taking it apart on my bedroom floor, losing small screws in the carpet and smelling burned solder. That mess wasn't just a project; it was my first lesson in mechanical patience.",
        "My journey toward computer science didn't start with code; it started with a frustration over video game load times. I wanted to understand why my old desktop struggled, leading me down a rabbit hole of hardware specs and registry tweaks."
    ],
    "ai_generated": [
        "In conclusion, my unwavering commitment to academic excellence and community service defines my prospective contributions to this institution. Furthermore, my leadership experience has equipped me with invaluable skills for future success.",
        "To summarize, overcoming obstacles is a fundamental aspect of the human experience. Through dedication and perseverance, individuals can unlock their full potential and make meaningful impacts on society."
    ],
    "ai_polished": [
        "When I was twelve, my grandfather bestowed upon me a defective analog radio. I spent several weeks disassembling it on my bedroom floor, frequently misplacing small screws and inhaling the distinct scent of burnt solder. This endeavor was not merely a hobby, but rather my initial encounter with engineering patience."
    ]
}

def analyze_text(text):
    req = urllib.request.Request(
        API_URL,
        data=json.dumps({"text": text}).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )
    with urllib.request.urlopen(req) as response:
        return json.loads(response.read().decode('utf-8'))

print("="*65)
print(f"{'Category':<15} | {'Avg PPL':<10} | {'Burstiness':<12} | {'Flagged Sents'}")
print("="*65)

for category, essays in SAMPLES.items():
    for idx, essay in enumerate(essays):
        res = analyze_text(essay)
        summary = res["summary"]
        print(f"{category.upper():<15} | {summary['avg_perplexity']:<10} | {summary['burstiness']:<12} | {summary['flagged_sentences']}/{summary['total_sentences']}")

print("="*65)
