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
+-------------------------------------------------------+
