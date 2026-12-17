# MedRL — PubMedQA Medical Question Answering Web Application

> **University Kasdi Merbah - Ouargla** · Faculty of New Technology of Information and Communication (FNTIC)  
> **Course:** Generative AI (ING5, 2026/2027) — **Lab 04:** *Reinforcement Learning for LLMs: Train, Build, Deploy and Share*  
> **Authors:** Nidhal Khazene & Taha Belachi  
> **Trained Model (Hugging Face Hub):** [`tahabelachi/pubmedqa-grpo-qwen0.5b`](https://huggingface.co/tahabelachi/pubmedqa-grpo-qwen0.5b)

---

## 1. Task Description (Option 2: Healthcare — PubMedQA)

This project implements **Option 2 (Healthcare)** from Lab 04:

- **Task:** Given a biomedical research **question** and its supporting research abstract **context**, the model predicts whether the evidence supports **`yes`**, **`no`**, or **`maybe`**, accompanied by a concise explanation grounded in the context.
- **Dataset:** **PubMedQA** — questions derived from peer-reviewed medical research articles paired with abstract contexts and ground-truth labels (`yes`, `no`, or `maybe`).
- **Fixed Reward Function (Option 2):**
  $$\text{reward}(\hat{y}, y) = \begin{cases} 1 & \text{if } \hat{y} = y \\ 0 & \text{otherwise} \end{cases}$$
- **Strict Local Inference Compliance:** All predictions are generated **100% locally** by our own GRPO RL-trained model [`tahabelachi/pubmedqa-grpo-qwen0.5b`](https://huggingface.co/tahabelachi/pubmedqa-grpo-qwen0.5b) via Hugging Face `transformers` and `torch`. No external or paid inference APIs are used anywhere in the application.

---

## 2. System Architecture

```text
┌────────────────────────────────────────────────────────────────────┐
│                Streamlit Frontend (frontend/app.py)                │
│  • Ask & Evaluate (Question + Context + Curated PubMedQA Samples)  │
│  • Ground-Truth Verification (live Option 2 binary reward)         │
│  • Query History Explorer (search, filter, CSV/JSON export)        │
│  • Live Analytics & Model Info Dashboard                           │
└───────────────────────────────┬────────────────────────────────────┘
                                │ HTTP REST (JSON)
                                ▼
┌────────────────────────────────────────────────────────────────────┐
│                 FastAPI Backend (backend/main.py)                  │
│  • POST   /api/predict               Run local model + save record │
│  • GET    /api/history               List/filter/search history    │
│  • GET    /api/history/{id}          Retrieve single prediction    │
│  • PATCH  /api/history/{id}/feedback Save ground truth & reward    │
│  • DELETE /api/history/{id}          Delete prediction record      │
│  • GET    /api/stats                 Aggregate counts & reward     │
│  • GET    /api/health & /api/model-info                            │
└───────────────┬───────────────────────────────────┬────────────────┘
                │                                   │
                ▼                                   ▼
┌─────────────────────────────────┐  ┌───────────────────────────────┐
│  Local HF Model Service         │  │  SQLite Database              │
│  (backend/services/)            │  │  (backend/database.py)        │
│  tahabelachi/pubmedqa-grpo-     │  │  data/pubmedqa.db             │
│  qwen0.5b (CUDA / MPS / CPU)    │  │  (WAL mode, indexed history)  │
└─────────────────────────────────┘  └───────────────────────────────┘
```

### Repository Layout

```text
.
├── AGENTS.md                        # Project guidelines & lab constraints
├── README.md                        # Project overview, metrics, examples, run guide
├── requirements.txt                 # Python dependencies
├── lab/
│   └── TP_ING5_GenAI_4.pdf          # Official Lab 04 specification
├── backend/
│   ├── config.py                    # Environment-based configuration
│   ├── database.py                  # SQLite schema, CRUD repository & Option 2 reward
│   ├── schemas.py                   # Pydantic request/response contracts
│   ├── main.py                      # FastAPI application factory & lifespan loader
│   ├── routers/
│   │   ├── health.py                # /api/health & /api/model-info
│   │   └── predictions.py           # /api/predict, /api/history, /api/stats
│   └── services/
│       ├── prompt.py                # Chat prompt builder & yes/no/maybe parser
│       └── model_service.py         # Thread-safe local Transformers inference service
├── frontend/
│   ├── api_client.py                # HTTP client talking to FastAPI
│   ├── samples.py                   # Curated PubMedQA sample cases
│   └── app.py                       # Streamlit interactive web application
├── scripts/
│   └── run_local.sh                 # One-command launcher for FastAPI + Streamlit
└── tests/
    ├── test_parser.py               # Prompt & parser unit tests
    ├── test_database.py             # SQLite & Option 2 reward unit tests
    ├── test_api.py                  # FastAPI endpoint integration tests
    └── test_frontend.py             # Streamlit UI smoke tests
```

---

## 3. Before / After RL Training Results

> **Note:** Replace the placeholder values below with the exact baseline and post-GRPO evaluation metrics recorded in the Part A executed notebook.

| Model / Stage | Dataset Split | Reward Function | Accuracy / Mean Reward | Notes |
| --- | --- | --- | --- | --- |
| Base model (`Qwen/Qwen2.5-0.5B-Instruct`, before GRPO) | PubMedQA Test | Option 2 Exact Match (`0`/`1`) | `TBD` *(from Part A notebook)* | Zero-shot baseline before RL |
| **RL-Trained Model (`tahabelachi/pubmedqa-grpo-qwen0.5b`, after GRPO)** | PubMedQA Test | Option 2 Exact Match (`0`/`1`) | `TBD` *(from Part A notebook)* | Best hyperparameter setup evaluated once on test set |

---

## 4. Five Examples (Including Failures)

The following five examples were run directly through our locally loaded RL-trained model (`tahabelachi/pubmedqa-grpo-qwen0.5b`) using greedy decoding (`do_sample=False`). You may also replace or supplement these with the 5 examples printed from your Part A test-split notebook.

| # | Medical Research Question | Ground Truth | Model Prediction | Option 2 Reward | Outcome & Model Rationale Summary |
| --- | --- | :---: | :---: | :---: | --- |
| 1 | *Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?* | `yes` | **`yes`** | **1** | **Correct.** Correctly identified mitochondrial aggregation around the nucleus and decreased membrane potential during early PCD. |
| 2 | *Does daily low-dose aspirin significantly reduce primary cardiovascular disease events in healthy older adults without prior CVD?* | `no` | **`no`** | **1** | **Correct.** Noted that aspirin did not significantly reduce primary CVD events and significantly increased major hemorrhage risk. |
| 3 | *Does vitamin D monotherapy consistently prevent hip fractures in community-dwelling older adults?* | `maybe` | **`no`** | **0** | **Failure (`maybe` → `no`).** The model over-committed to `no` despite summarizing the mixed/uncertain evidence across institutionalized vs. community cohorts — a classic PubMedQA `maybe` boundary error. |
| 4 | *Is early administration of broad-spectrum intravenous antibiotics associated with reduced in-hospital mortality in septic shock?* | `yes` | **`yes`** | **1** | **Correct.** Cited that administering broad-spectrum antibiotics within the first hour significantly improved survival in septic shock. |
| 5 | *Does arthroscopic debridement provide superior pain relief compared with placebo surgery in patients with knee osteoarthritis?* | `no` | **`no`** | **1** | **Correct.** Correctly noted no significant difference in pain relief versus placebo over 24 months. |

---

## 5. Live App / 1-Minute Demo Video

- **Trained Model on Hugging Face Hub:** https://huggingface.co/tahabelachi/pubmedqa-grpo-qwen0.5b
- **1-Minute Demo Video / Live Link:** *(Add your recorded demo video link here after recording locally)*

---

## 6. How to Install and Run Locally

### Prerequisites
- Python **3.10+** (tested with Python 3.12)
- Internet connection on the first run to download `tahabelachi/pubmedqa-grpo-qwen0.5b` (~1 GB) into the local Hugging Face cache; subsequent runs work completely offline.
- Runs automatically on **CUDA**, **Apple Silicon MPS**, or **CPU**.

### Step 1: Clone & Install Dependencies

```bash
git clone <your-github-repo-url>
cd Lab4

python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Run the Application

#### Option A — One-Command Launcher (macOS / Linux)
```bash
./scripts/run_local.sh
```
This starts:
- **FastAPI Backend:** `http://127.0.0.1:8000` (interactive Swagger docs at `http://127.0.0.1:8000/docs`)
- **Streamlit Frontend:** `http://127.0.0.1:8501`

#### Option B — Run Backend and Frontend in Separate Terminals

**Terminal 1 — Start FastAPI Backend (downloads & loads `tahabelachi/pubmedqa-grpo-qwen0.5b`):**
```bash
source .venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Start Streamlit Frontend:**
```bash
source .venv/bin/activate
streamlit run frontend/app.py --server.port 8501
```

Open `http://127.0.0.1:8501` in your browser.

### Optional Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_ID` | `tahabelachi/pubmedqa-grpo-qwen0.5b` | Hugging Face model ID loaded locally |
| `MODEL_DEVICE` | `auto` | Execution device (`auto`, `cuda`, `mps`, or `cpu`) |
| `DATABASE_PATH` | `data/pubmedqa.db` | Path to the local SQLite database file |
| `LOAD_MODEL_ON_STARTUP` | `true` | Load the model during FastAPI startup (`false` loads lazily on first request) |
| `BACKEND_URL` | `http://127.0.0.1:8000` | FastAPI base URL used by Streamlit |

---

## 7. Running Automated Tests

```bash
source .venv/bin/activate
PYTHONPATH=. pytest -v
```

> **Disclaimer:** MedRL is an academic research prototype built for educational evaluation on PubMedQA. It is **not** a certified medical device and must not be used for clinical diagnosis or patient care.
