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
├── lab04_grpo_pubmedqa.ipynb        # Executed Part A Colab notebook (GRPO training, curves, log)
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

Results recorded from the executed Part A notebook ([`lab04_grpo_pubmedqa.ipynb`](lab04_grpo_pubmedqa.ipynb)) on **PubMedQA (`pqa_labeled`, 1,000 samples)**:
- **Splits:** Train = `700` | Validation = `100` | Test = `200` (test label distribution: `yes`: 113, `no`: 69, `maybe`: 18)

| Model / Stage | Dataset Split | Reward Function | Test Accuracy / Mean Reward | Valid-Format Rate | Notes |
| --- | --- | --- | :---: | :---: | --- |
| Base model (`Qwen/Qwen2.5-0.5B-Instruct`, before GRPO) | PubMedQA Test (`n=200`) | Option 2 Exact Match (`0`/`1`) | **0.26** (26.0%) | 0.66 (66.0%) | Zero-shot baseline before RL (Val acc: `0.26`) |
| **RL-Trained Model (`tahabelachi/pubmedqa-grpo-qwen0.5b`, after GRPO)** | PubMedQA Test (`n=200`) | Option 2 Exact Match (`0`/`1`) | **0.67** (67.0%) | **1.00** (100.0%) | Best setup (`r4_gens4`: `lr=1e-5`, `gens=4`, `rank=16`, `steps=100`), evaluated once on test set (+41.0 pp) |

### Hyperparameter Tuning & Experiments Log

| Run | Learning Rate | Generations (`gens`) | LoRA Rank | Steps | Final Train Reward | Validation Accuracy |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `r1_lr2e-5` | `2e-5` | 8 | 16 | 100 | 0.620 | 0.53 |
| `r2_lr5e-5` | `5e-5` | 8 | 16 | 100 | 0.620 | 0.53 |
| `r3_lr1e-5` | `1e-5` | 8 | 16 | 100 | 0.637 | 0.58 |
| **`r4_gens4` (Best)** | **`1e-5`** | **4** | **16** | **100** | **0.595** | **0.64** |

---

## 4. Five Examples (Including Failures)

The following five test-set examples are taken directly from the executed Part A evaluation in [`lab04_grpo_pubmedqa.ipynb`](lab04_grpo_pubmedqa.ipynb):

| # | Medical Research Question (PubMedQA Test) | Ground Truth | Model Output | Option 2 Reward | Outcome |
| --- | --- | :---: | :---: | :---: | --- |
| 1 | *Can nonproliferative breast disease and proliferative breast disease without atypia be distinguished by fine-needle aspiration cytology?* | `no` | `<answer>no</answer>` | **1** | **OK** |
| 2 | *Blunt trauma in intoxicated patients: is computed tomography of the abdomen always necessary?* | `no` | `<answer>no</answer>` | **1** | **OK** |
| 3 | *Does loss of consciousness predict neuropsychological decrements after concussion?* | `no` | `<answer>no</answer>` | **1** | **OK** |
| 4 | *Does aerobic fitness influence microvascular function in healthy adults at risk of developing Type 2 diabetes?* | `maybe` | `<answer>no</answer>` | **0** | **FAIL (`maybe` → `no`)** — Model over-committed to `no` on an inconclusive/mixed-evidence `maybe` case. |
| 5 | *Do prerecorded lecture VODcasts affect lecture attendance of first-yearpre-clinical Graduate Entry to Medicine students?* | `no` | `<answer>yes</answer>` | **0** | **FAIL (`no` → `yes`)** — Model misclassified the abstract conclusion as `yes` instead of `no`. |

---

## 5. Live App / 1-Minute Demo Video & Deliverables

- **Executed Training Notebook:** [`lab04_grpo_pubmedqa.ipynb`](lab04_grpo_pubmedqa.ipynb) (includes reward curves, before/after metrics, experiments log, and 5 test examples)
- **Trained Model on Hugging Face Hub:** https://huggingface.co/tahabelachi/pubmedqa-grpo-qwen0.5b
- **1-Minute Demo Video (Google Drive):** https://drive.google.com/drive/u/1/folders/12Oj8IuSjbuqXIHPGpifaR_ZaeVWgRiig

---

## 6. How to Install and Run Locally

### Prerequisites
- Python **3.10+** (tested with Python 3.12)
- Internet connection on the first run to download `tahabelachi/pubmedqa-grpo-qwen0.5b` (~1 GB) into the local Hugging Face cache; subsequent runs work completely offline.
- Runs automatically on **CUDA**, **Apple Silicon MPS**, or **CPU**.

### Step 1: Clone & Install Dependencies

```bash
git clone https://github.com/Nidhal-Khazene/Healthcare-Reinforcement-Learning-for-LLMs.git
cd Healthcare-Reinforcement-Learning-for-LLMs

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
