 # Admissions AI Essay Inspector

A local, privacy-first statistical text analyzer and non-LLM wrapper designed to evaluate admissions essays. The system distinguishes between human-written and machine-generated content by evaluating lexical entropy, token-probability ranks, and structural rhythm without relying on external cloud APIs.

---

## 🚀 Key Features

* **100% Local Inference:** Runs entirely on local system hardware using a lightweight **GPT-2** backbone via Hugging Face Transformers and PyTorch.
* **Tri-State Ensemble Verdict Engine:** Avoids rigid binary classifications by introducing a **Grey Area / Mixed** tier alongside **Human Written** and **AI Generated** categorizations.
* **Sentence-Level Interactive Annotations:** Highlights sentences dynamically to separate natural human phrasing from machine-like predictable patterns.
* **Granular Evidence Panel:** Click any sentence in the passage to inspect individual token perplexity, top-10 probability ratios, and classifier reasoning.
* **Scikit-Learn Integration:** Supports trained machine learning classifiers via joblib artifacts for enhanced probabilistic sensitivity.

---

## 🛠️ System Architecture & Tech Stack

* **Frontend:** Single-file responsive interface built with HTML5 and **Tailwind CSS**.
* **Backend Framework:** **FastAPI** handling CORS middleware and asynchronous request processing.
* **NLP & Tokenization:** **NLTK** (`sent_tokenize`) for precise sentence segmentation.
* **Inference Engine:** **Hugging Face Transformers** (`GPT2LMHeadModel`, `GPT2Tokenizer`) powered by **PyTorch**.
* **Classifier Backend:** Scikit-Learn probabilistic classifier (`ai_detector_clf.joblib`).

```text
+-------------------------------------------------------+
|                 Frontend (index.html)                 |
|   - Tailwind CSS UI Framework                         |
|   - Interactive Sentence Highlighting & Evidence Panel|
|   - Dynamic Final Verdict Card                        |
+---------------------------+---------------------------+
                            | HTTP POST (/analyze)
                            v
+-------------------------------------------------------+
|                 Backend (FastAPI, main.py)            |
|   - Text Preprocessing & Regex Normalization          |
|   - NLTK Sentence Tokenization                        |
|   - PyTorch + Hugging Face GPT-2 Inference            |
|   - Scikit-Learn Classifier Inference                 |
|   - Multi-Factor Verdict Ensemble Logic               |
+-------------------------------------------------------+```


##Markdown# Admissions AI Essay Inspector

A local, privacy-first statistical text analyzer and non-LLM wrapper designed to evaluate admissions essays.
 The system distinguishes between human-written and machine-generated content by evaluating lexical entropy, token-probability ranks, and structural rhythm without relying on external cloud APIs.

---

## 🚀 Key Features

* **100% Local Inference:** Runs entirely on local system hardware using a lightweight **GPT-2** backbone via Hugging Face Transformers and PyTorch.
* **Tri-State Ensemble Verdict Engine:** Avoids rigid binary classifications by introducing a **Grey Area / Mixed** tier alongside **Human Written** and **AI Generated** categorizations.
* **Sentence-Level Interactive Annotations:** Highlights sentences dynamically to separate natural human phrasing from machine-like predictable patterns.
* **Granular Evidence Panel:** Click any sentence in the passage to inspect individual token perplexity, top-10 probability ratios, and classifier reasoning.
* **Scikit-Learn Integration:** Supports trained machine learning classifiers via joblib artifacts for enhanced probabilistic sensitivity.

---

## 🛠️ System Architecture & Tech Stack

* **Frontend:** Single-file responsive interface built with HTML5 and **Tailwind CSS**.
* **Backend Framework:** **FastAPI** handling CORS middleware and asynchronous request processing.
* **NLP & Tokenization:** **NLTK** (`sent_tokenize`) for precise sentence segmentation.
* **Inference Engine:** **Hugging Face Transformers** (`GPT2LMHeadModel`, `GPT2Tokenizer`) powered by **PyTorch**.
* **Classifier Backend:** Scikit-Learn probabilistic classifier (`ai_detector_clf.joblib`).

```text
+-------------------------------------------------------+
|                 Frontend (index.html)                 |
|   - Tailwind CSS UI Framework                         |
|   - Interactive Sentence Highlighting & Evidence Panel|
|   - Dynamic Final Verdict Card                        |
+---------------------------+---------------------------+
                            | HTTP POST (/analyze)
                            v
+-------------------------------------------------------+
|                 Backend (FastAPI, main.py)            |
|   - Text Preprocessing & Regex Normalization          |
|   - NLTK Sentence Tokenization                        |
|   - PyTorch + Hugging Face GPT-2 Inference            |
|   - Scikit-Learn Classifier Inference                 |
|   - Multi-Factor Verdict Ensemble Logic               |
+-------------------------------------------------------+
📊 Theoretical Foundations & Mathematical FormulasThe inspector evaluates text distribution across three foundational metrics:
1. Perplexity ($PPL$)Perplexity measures how predictable a sequence of tokens is to the language model, derived from cross-entropy loss:
$$PPL(W) = \exp \left( -\frac{1}{N} \sum_{i=1}^{N} \log P(w_i \mid w_1, w_2, \dots, w_{i-1}) \right)$$Thresholds: $PPL < 45$ indicates
predictable machine phrasing; $PPL > 80$ indicates natural human entropy.2. Top-K Token Match RatioCalculates the proportion of tokens
matching the model's top-10 most probable next tokens:$$\text{Top-10 Ratio} = \frac{1}{N-1} \sum_{i=2}^{N} \mathbb{I} \left( w_i \in \text{Top10}(w_{<i}) \right)$$3.
 Structural Burstiness ($B$)Measures the standard deviation of sentence-level perplexities normalized
by the document mean ($\mu_{ppl}$):$$B = \frac{\sigma_{ppl}}{\mu_{ppl}}$$Thresholds: $B < 0.60$ flags uniform machine cadence
; $B > 0.90$ signals varied human sentence construction.💡 Design Rationale: Why a Grey Area?Strict binary detectors (100% AI vs. 100% Human)
 introduce high false-positive rates on formal, structured, or polished human writing (such as academic essays or text refined
via grammar-checking software).The system implements a Tri-State Ensemble Decision Logic:Human Written: Low flagged sentence
 ratio ($< 25$) and high mean perplexity ($> 55$).AI Generated: High flagged ratio ($> 50$) or low mean perplexity ($< 45$).Grey Area / Mixed: Handles hybrid text distributions, acknowledging that probabilistic classifiers evaluate likelihood patterns rather than absolute ground truths.📁 Project StructurePlaintextadmissions-essay-inspector/
│
├── main.py                  # FastAPI backend server
├── ai_detector_clf.joblib   # Pre-trained Scikit-Learn classifier artifact
├── index.html               # Frontend dashboard UI
└── README.md                # Project documentation
⚙️ Installation & Setup1. PrerequisitesEnsure you have Python 3.9+ installed along with PyTorch, FastAPI, and Transformers.2. Install DependenciesBashpip install fastapi uvicorn torch transformers nltk joblib numpy pydantic
3. Place Classifier ArtifactEnsure your trained Scikit-Learn model file (ai_detector_clf.joblib) resides in the root project directory alongside main.py.🏃 Running the ApplicationStep 1: Start the FastAPI BackendLaunch the server using Uvicorn:Bashuvicorn main:app --reload --port 8000
The API will be available at http://localhost:8000.Step 2: Open the Frontend DashboardSimply open the index.html file directly in any modern web browser. It will automatically connect to the local FastAPI endpoint.🔌 API DocumentationPOST /analyzeAnalyzes an admissions essay text payload and returns sentence-level metrics, global document statistics, and a synthesized final verdict.Request Body:JSON{
  "text": "Student essay text goes here..."
}
Response Schema:JSON{
  "summary": {
    "avg_perplexity": 65.42,
    "burstiness": 0.85,
    "total_sentences": 12,
    "flagged_sentences": 2
  },
  "final_verdict": {
    "label": "Human Written",
    "category": "Human",
    "color": "#22c55e",
    "explanation": "Document displays high structural entropy...",
    "confidence": 88
  },
  "guidelines": { ... },
  "sentences": [
    {
      "id": 0,
      "text": "Sentence text...",
      "perplexity": 72.1,
      "top_10_ratio": 0.45,
      "ai_probability": 0.12,
      "flagged": false,
      "reason": "Natural human cadence (88% human confidence)"
    }
  ]
}
