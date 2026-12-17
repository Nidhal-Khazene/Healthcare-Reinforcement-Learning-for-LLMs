# AGENTS.md

## Project Overview

- **Course**: University Kasdi Merbah - Ouargla (FNTIC / GenAI — ING5, 2026/2027) — Lab 04: *Reinforcement Learning for LLMs: Train, Build, Deploy and Share*
- **Participants**: Nidhal Khazene and Taha Belachi
- **Selected Project**: **Option 2 — Healthcare**
- **Requirements Reference**: `lab/TP_ING5_GenAI_4.pdf` (authoritative source for all lab requirements)

## Trained Model

- **Hugging Face Model**: [`tahabelachi/pubmedqa-grpo-qwen0.5b`](https://huggingface.co/tahabelachi/pubmedqa-grpo-qwen0.5b)
- This model is **our own RL-trained model** pushed to the Hugging Face Hub.
- The application must download and run inference directly with this trained model via Hugging Face (`transformers` / `huggingface_hub`).

## Tech Stack

- **Backend**: FastAPI (serves REST API endpoints and model inference)
- **Database**: SQLite (local persistence for queries, responses, and app data)
- **Model Source**: Hugging Face Hub (`tahabelachi/pubmedqa-grpo-qwen0.5b`)
- **Frontend**: Streamlit (interactive web UI communicating with the FastAPI backend)

## Requirements (from `lab/TP_ING5_GenAI_4.pdf`)

### Option 2: Healthcare Specification
- **Task**: The model reads a medical question together with its context and answers `yes`, `no`, or `maybe`.
- **Dataset**: **PubMedQA** — medical research paper questions, each with a `question`, `context`, and ground-truth answer (`yes`, `no`, or `maybe`).
- **Reward Function** *(must not be modified)*: `1` if the final answer is correct, `0` otherwise.

### Part A: RL Training & Evaluation
- Define train, validation, and test splits and print their sizes.
- Use the fixed Option 2 reward function without changing it.
- Improve the model by tuning one hyperparameter at a time and logging every run in an experiment log.
- Train the best setup, then evaluate **once** on the test set.
- Show 5 examples (including failures).
- Save the trained model and push it to the Hugging Face Hub (`tahabelachi/pubmedqa-grpo-qwen0.5b`).

### Part B: Web Application
- Build a web app (Streamlit frontend + FastAPI backend + SQLite database) where a user can submit a medical question and context and see the model's answer (`yes`, `no`, or `maybe`).
- The app **must** use our trained model (`tahabelachi/pubmedqa-grpo-qwen0.5b`).
- Support running locally for recording a 1-minute demo video (online hosting is optional).
- Include clean application code, a requirements file (`requirements.txt`), and a `README.md` explaining how to run the app.

### Strict Rules
- **Forbidden (disqualification)**:
  - Never use a paid API or any online inference service to generate answers in the web app or during training. All answers must come from our own trained model (`tahabelachi/pubmedqa-grpo-qwen0.5b`).
- **Allowed**:
  - Free GPUs (Google Colab / Kaggle) and saving checkpoints to Google Drive or Hugging Face Hub.
  - Open-source libraries (TRL, PEFT, Unsloth, Transformers, FastAPI, SQLite, Streamlit, etc.).
  - Using a quantized version of our trained model for deployment if needed.

### Deliverables
1. **Executed notebook** including reward curves, before/after metrics, and the experiments log.
2. **Trained model on Hugging Face Hub**: `https://huggingface.co/tahabelachi/pubmedqa-grpo-qwen0.5b`.
3. **Public GitHub repository** containing:
   - Full application code (FastAPI backend, SQLite database, Streamlit frontend)
   - `requirements.txt`
   - `README.md` with:
     - Task description
     - Before/after results table
     - 5 examples (including failures)
     - Link to the live app or 1-minute demo video
     - Clear instructions on how to install and run the project

## Development Guidelines for Agents

- Always consult `lab/TP_ING5_GenAI_4.pdf` if any lab constraint or deliverable detail needs verification.
- Never introduce paid LLM APIs or external hosted inference endpoints; always load `tahabelachi/pubmedqa-grpo-qwen0.5b` from Hugging Face.
- Keep the architecture modular across the FastAPI backend, SQLite database layer, Hugging Face model loader/inference service, and Streamlit frontend.
- Keep `requirements.txt` and `README.md` synchronized with any code or dependency changes.
