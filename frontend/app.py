"""Streamlit frontend for MedRL — PubMedQA Clinical Evidence Assistant."""

from __future__ import annotations

import csv
import html
import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from frontend.api_client import BackendAPIError, MedRLApiClient
from frontend.samples import SAMPLE_CASES

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
MODEL_HUB_URL = "https://huggingface.co/tahabelachi/pubmedqa-grpo-qwen0.5b"

VERDICT_STYLES: dict[str, dict[str, str]] = {
    "yes": {
        "label": "YES",
        "emoji": "✅",
        "bg": "rgba(16, 185, 129, 0.14)",
        "border": "#10b981",
        "text": "#059669",
        "desc": "The provided research context supports an affirmative conclusion.",
    },
    "no": {
        "label": "NO",
        "emoji": "❌",
        "bg": "rgba(239, 68, 68, 0.14)",
        "border": "#ef4444",
        "text": "#dc2626",
        "desc": "The provided research context refutes or does not support the hypothesis.",
    },
    "maybe": {
        "label": "MAYBE",
        "emoji": "⚖️",
        "bg": "rgba(245, 158, 11, 0.16)",
        "border": "#f59e0b",
        "text": "#d97706",
        "desc": "The provided evidence is mixed, conditional, or inconclusive.",
    },
}


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1180px;
            }
            .medrl-hero {
                padding: 1.25rem 1.5rem;
                border-radius: 14px;
                border: 1px solid rgba(128, 128, 128, 0.22);
                background: linear-gradient(135deg, rgba(14, 165, 233, 0.08), rgba(16, 185, 129, 0.06));
                margin-bottom: 1.25rem;
            }
            .medrl-hero h1 {
                margin: 0 0 0.35rem 0;
                font-size: 1.85rem;
                letter-spacing: -0.02em;
            }
            .medrl-hero p {
                margin: 0;
                opacity: 0.88;
                font-size: 0.98rem;
            }
            .verdict-card {
                padding: 1.25rem 1.5rem;
                border-radius: 14px;
                border-left: 6px solid var(--border-color);
                background: var(--bg-color);
                margin: 0.75rem 0 1rem 0;
            }
            .verdict-title {
                font-size: 1.65rem;
                font-weight: 800;
                letter-spacing: 0.03em;
                color: var(--text-color);
                margin-bottom: 0.25rem;
            }
            .verdict-subtitle {
                font-size: 0.92rem;
                opacity: 0.85;
                margin-bottom: 0.75rem;
            }
            .verdict-explanation {
                font-size: 1.02rem;
                line-height: 1.55;
                margin-top: 0.5rem;
            }
            .pill-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.45rem;
                margin-top: 0.85rem;
            }
            .meta-pill {
                display: inline-block;
                padding: 0.22rem 0.65rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 600;
                border: 1px solid rgba(128, 128, 128, 0.28);
                background: rgba(128, 128, 128, 0.08);
            }
            .reward-pass {
                border-color: #10b981;
                color: #059669;
                background: rgba(16, 185, 129, 0.14);
            }
            .reward-fail {
                border-color: #ef4444;
                color: #dc2626;
                background: rgba(239, 68, 68, 0.14);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_timestamp(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return iso_str


def render_verdict_card(record: dict[str, Any]) -> None:
    answer = record["predicted_answer"]
    style = VERDICT_STYLES.get(answer, VERDICT_STYLES["maybe"])
    safe_explanation = html.escape(record.get("explanation") or "No additional rationale generated.")
    safe_model = html.escape(record.get("model_id", ""))
    safe_device = html.escape(record.get("device", "unknown"))

    reward_pill = ""
    if record.get("ground_truth") is not None and record.get("reward") is not None:
        gt = html.escape(str(record["ground_truth"]).upper())
        if record["reward"] == 1:
            reward_pill = (
                f'<span class="meta-pill reward-pass">Option 2 Reward: 1 (Matches {gt})</span>'
            )
        else:
            reward_pill = (
                f'<span class="meta-pill reward-fail">Option 2 Reward: 0 (Expected {gt})</span>'
            )

    card_html = f"""
    <div class="verdict-card" style="--border-color:{style['border']}; --bg-color:{style['bg']}; --text-color:{style['text']};">
        <div class="verdict-title">{style['emoji']} Predicted Answer: {style['label']}</div>
        <div class="verdict-subtitle">{style['desc']}</div>
        <div class="verdict-explanation"><strong>Model Rationale:</strong> {safe_explanation}</div>
        <div class="pill-row">
            <span class="meta-pill">Record #{record['id']}</span>
            <span class="meta-pill">Model: {safe_model}</span>
            <span class="meta-pill">Device: {safe_device}</span>
            <span class="meta-pill">Latency: {record['latency_ms']:.0f} ms</span>
            {reward_pill}
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "backend_url": DEFAULT_BACKEND_URL,
        "question_input": "",
        "context_input": "",
        "ground_truth_input": "None (unlabeled)",
        "last_prediction": None,
        "sample_selector": "-- Select a PubMedQA sample --",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def records_to_csv(records: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    fieldnames = [
        "id",
        "created_at",
        "question",
        "context",
        "predicted_answer",
        "explanation",
        "ground_truth",
        "reward",
        "latency_ms",
        "model_id",
        "device",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for item in records:
        writer.writerow({field: item.get(field) for field in fieldnames})
    return buffer.getvalue()


def render_sidebar() -> tuple[MedRLApiClient, dict[str, Any] | None, dict[str, Any]]:
    with st.sidebar:
        st.markdown("## 🩺 MedRL PubMedQA")
        st.caption("Option 2: Healthcare · RL-Trained LLM (GRPO)")

        backend_url = st.text_input(
            "FastAPI Backend URL",
            value=st.session_state["backend_url"],
            help="Base URL of the local FastAPI inference server.",
        ).strip() or DEFAULT_BACKEND_URL
        st.session_state["backend_url"] = backend_url

        client = MedRLApiClient(base_url=backend_url)

        health: dict[str, Any] | None = None
        stats: dict[str, Any] | None = None
        try:
            health = client.get_health()
            stats = client.get_stats()
        except BackendAPIError as exc:
            st.error("FastAPI backend is offline.")
            st.caption(str(exc))
            st.code("uvicorn backend.main:app --host 127.0.0.1 --port 8000", language="bash")

        if health is not None:
            if health.get("model_loaded"):
                st.success(
                    f"Model Ready · `{health.get('device', 'cpu')}`\n\n"
                    f"`{health.get('model_id')}`"
                )
            elif health.get("error"):
                st.error(f"Model load error: {health['error']}")
            else:
                st.warning("Backend online — model will load on first request.")

        st.divider()
        st.markdown("### Inference Settings")
        max_new_tokens = st.slider(
            "Max New Tokens",
            min_value=16,
            max_value=256,
            value=128,
            step=16,
            help="Maximum number of tokens generated by the local model.",
        )
        decoding_mode = st.radio(
            "Decoding Strategy",
            options=["Greedy (Deterministic)", "Sampling"],
            index=0,
            help="Greedy decoding is deterministic and recommended for PubMedQA.",
        )
        do_sample = decoding_mode == "Sampling"
        temperature = 0.7
        if do_sample:
            temperature = st.slider(
                "Temperature",
                min_value=0.1,
                max_value=1.2,
                value=0.7,
                step=0.1,
            )

        if stats is not None:
            st.divider()
            st.markdown("### Live SQLite Summary")
            col1, col2 = st.columns(2)
            col1.metric("Queries", stats["total_predictions"])
            col2.metric("Avg Latency", f"{stats['average_latency_ms']:.0f} ms")
            if stats["accuracy"] is not None:
                st.metric(
                    "Evaluated Reward (Acc)",
                    f"{stats['accuracy'] * 100:.1f}%",
                    help=f"{stats['correct_count']}/{stats['evaluated_count']} labeled predictions correct",
                )

        st.divider()
        st.markdown(
            f"**Model Hub:** [tahabelachi/pubmedqa-grpo-qwen0.5b]({MODEL_HUB_URL})\n\n"
            "**Course:** UKMO · FNTIC / GenAI (ING5) — Lab 04\n\n"
            "**Authors:** Nidhal Khazene & Taha Belachi"
        )
        st.info(
            "Research prototype for educational evaluation on PubMedQA. "
            "Not intended for clinical diagnosis or medical advice."
        )

    gen_config = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature,
    }
    return client, health, gen_config


def render_qa_tab(
    client: MedRLApiClient,
    backend_online: bool,
    gen_config: dict[str, Any],
) -> None:
    st.markdown("#### Quick Load a PubMedQA Sample Case")
    sample_titles = ["-- Select a PubMedQA sample --"] + [s.title for s in SAMPLE_CASES]
    sel_col, btn_col, clear_col = st.columns([4, 1.2, 1])

    with sel_col:
        chosen_title = st.selectbox(
            "Curated Sample Cases",
            options=sample_titles,
            key="sample_selector",
            label_visibility="collapsed",
        )
    with btn_col:
        if st.button("Load Sample", width="stretch"):
            for sample in SAMPLE_CASES:
                if sample.title == chosen_title:
                    st.session_state["question_input"] = sample.question
                    st.session_state["context_input"] = sample.context
                    st.session_state["ground_truth_input"] = sample.ground_truth
                    st.rerun()
    with clear_col:
        if st.button("Clear", width="stretch"):
            st.session_state["question_input"] = ""
            st.session_state["context_input"] = ""
            st.session_state["ground_truth_input"] = "None (unlabeled)"
            st.session_state["last_prediction"] = None
            st.rerun()

    st.markdown("#### Submit Medical Question & Research Context")
    with st.form("pubmedqa_form", clear_on_submit=False):
        question = st.text_input(
            "Medical Research Question",
            key="question_input",
            placeholder="e.g., Does early antibiotic administration reduce mortality in septic shock?",
        )
        context = st.text_area(
            "Research Abstract / Clinical Context",
            key="context_input",
            height=210,
            placeholder=(
                "Paste the biomedical study abstract, methods, results, or clinical findings "
                "that the model should evaluate..."
            ),
        )
        gt_col, submit_col = st.columns([2, 1.5])
        with gt_col:
            gt_choice = st.selectbox(
                "Optional Ground Truth (computes fixed Option 2 binary reward)",
                options=["None (unlabeled)", "yes", "no", "maybe"],
                key="ground_truth_input",
            )
        with submit_col:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button(
                "🔬 Predict Answer (Yes / No / Maybe)",
                type="primary",
                width="stretch",
                disabled=not backend_online,
            )

    if submitted:
        if not question.strip() or len(question.strip()) < 3:
            st.warning("Please enter a medical research question (at least 3 characters).")
        elif not context.strip() or len(context.strip()) < 10:
            st.warning("Please provide the supporting medical context (at least 10 characters).")
        else:
            ground_truth = None if gt_choice == "None (unlabeled)" else gt_choice
            with st.spinner("Running local inference on tahabelachi/pubmedqa-grpo-qwen0.5b..."):
                try:
                    prediction = client.predict(
                        question=question.strip(),
                        context=context.strip(),
                        max_new_tokens=gen_config["max_new_tokens"],
                        do_sample=gen_config["do_sample"],
                        temperature=gen_config["temperature"],
                        ground_truth=ground_truth,
                    )
                    st.session_state["last_prediction"] = prediction
                except BackendAPIError as exc:
                    st.error(f"Prediction failed: {exc}")

    record = st.session_state.get("last_prediction")
    if record:
        st.divider()
        st.markdown("### Model Verdict")
        render_verdict_card(record)

        st.markdown("##### Verify Ground Truth (Option 2 Reward: `1` if correct, `0` otherwise)")
        fb_cols = st.columns([1, 1, 1, 3])
        for idx, label in enumerate(["yes", "no", "maybe"]):
            if fb_cols[idx].button(
                f"Mark {label.upper()}",
                key=f"fb_latest_{record['id']}_{label}",
                width="stretch",
                disabled=not backend_online,
            ):
                try:
                    updated = client.submit_feedback(record["id"], label)
                    st.session_state["last_prediction"] = updated
                    st.rerun()
                except BackendAPIError as exc:
                    st.error(f"Could not save feedback: {exc}")

        with st.expander("Inspect Raw Model Generation & Saved Record"):
            st.markdown("**Verbatim Output from `tahabelachi/pubmedqa-grpo-qwen0.5b`:**")
            st.code(record["raw_response"], language="text")
            st.json(
                {
                    "id": record["id"],
                    "predicted_answer": record["predicted_answer"],
                    "ground_truth": record["ground_truth"],
                    "reward": record["reward"],
                    "latency_ms": record["latency_ms"],
                    "model_id": record["model_id"],
                    "device": record["device"],
                    "max_new_tokens": record["max_new_tokens"],
                    "created_at": record["created_at"],
                }
            )


def render_history_tab(client: MedRLApiClient, backend_online: bool) -> None:
    if not backend_online:
        st.info("Start the FastAPI backend to browse SQLite query history.")
        return

    filter_col, search_col, refresh_col = st.columns([1.4, 3, 1])
    with filter_col:
        answer_filter = st.selectbox(
            "Filter by Answer",
            options=["All", "yes", "no", "maybe"],
        )
    with search_col:
        search_query = st.text_input(
            "Search Question / Context",
            placeholder="Filter saved queries by keyword...",
        )
    with refresh_col:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        st.button("🔄 Refresh", width="stretch")

    try:
        history = client.get_history(
            answer=None if answer_filter == "All" else answer_filter,
            search=search_query or None,
            limit=100,
        )
    except BackendAPIError as exc:
        st.error(f"Failed to load history: {exc}")
        return

    items: list[dict[str, Any]] = history.get("items", [])
    total = history.get("total", 0)

    head_col, exp_csv_col, exp_json_col = st.columns([3, 1, 1])
    head_col.markdown(f"Showing **{len(items)}** of **{total}** stored prediction(s).")
    if items:
        exp_csv_col.download_button(
            "⬇️ Export CSV",
            data=records_to_csv(items),
            file_name="pubmedqa_history.csv",
            mime="text/csv",
            width="stretch",
        )
        exp_json_col.download_button(
            "⬇️ Export JSON",
            data=json.dumps(items, indent=2),
            file_name="pubmedqa_history.json",
            mime="application/json",
            width="stretch",
        )

    if not items:
        st.info("No saved predictions match your current filter. Submit a question in the Ask tab!")
        return

    for item in items:
        ans = item["predicted_answer"]
        emoji = VERDICT_STYLES[ans]["emoji"]
        reward_tag = ""
        if item.get("reward") is not None:
            reward_tag = f" · Reward: {item['reward']}"
        title = (
            f"#{item['id']} {emoji} [{ans.upper()}] {item['question'][:95]}"
            f"{'...' if len(item['question']) > 95 else ''}"
            f" ({item['latency_ms']:.0f} ms{reward_tag})"
        )
        with st.expander(title):
            st.caption(
                f"Saved: {format_timestamp(item['created_at'])} · "
                f"Model: `{item['model_id']}` · Device: `{item['device']}`"
            )
            st.markdown(f"**Question:** {item['question']}")
            st.markdown(f"**Context:** {item['context']}")
            st.markdown(f"**Predicted Answer:** `{ans}`")
            st.markdown(f"**Rationale:** {item['explanation']}")
            if item.get("ground_truth"):
                st.markdown(
                    f"**Ground Truth:** `{item['ground_truth']}` · "
                    f"**Option 2 Reward:** `{item['reward']}`"
                )

            act_cols = st.columns([1, 1, 1, 1.5, 1.5])
            for idx, label in enumerate(["yes", "no", "maybe"]):
                if act_cols[idx].button(
                    f"GT: {label}",
                    key=f"hist_gt_{item['id']}_{label}",
                    width="stretch",
                ):
                    try:
                        client.submit_feedback(item["id"], label)
                        st.rerun()
                    except BackendAPIError as exc:
                        st.error(str(exc))

            if act_cols[4].button(
                "🗑️ Delete",
                key=f"hist_del_{item['id']}",
                width="stretch",
            ):
                try:
                    client.delete_prediction(item["id"])
                    if (
                        st.session_state.get("last_prediction")
                        and st.session_state["last_prediction"]["id"] == item["id"]
                    ):
                        st.session_state["last_prediction"] = None
                    st.rerun()
                except BackendAPIError as exc:
                    st.error(str(exc))

    with st.expander("⚠️ Danger Zone — Clear SQLite History"):
        confirm = st.checkbox("I confirm I want to delete all stored prediction records.")
        if st.button("Clear All History", disabled=not confirm, type="secondary"):
            try:
                client.clear_history()
                st.session_state["last_prediction"] = None
                st.rerun()
            except BackendAPIError as exc:
                st.error(str(exc))


def render_analytics_tab(client: MedRLApiClient, backend_online: bool) -> None:
    if not backend_online:
        st.info("Start the FastAPI backend to inspect live analytics and model metadata.")
        return

    try:
        stats = client.get_stats()
        model_info = client.get_model_info()
    except BackendAPIError as exc:
        st.error(f"Could not fetch analytics: {exc}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions", stats["total_predictions"])
    c2.metric("Average Latency", f"{stats['average_latency_ms']:.1f} ms")
    c3.metric("Labeled Evaluations", stats["evaluated_count"])
    acc_display = (
        f"{stats['accuracy'] * 100:.1f}%"
        if stats["accuracy"] is not None
        else "N/A"
    )
    c4.metric("Mean Option 2 Reward", acc_display)

    st.divider()
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown("### Prediction Distribution (`yes` / `no` / `maybe`)")
        dist = stats["answer_distribution"]
        df = pd.DataFrame(
            {
                "Answer": ["yes", "no", "maybe"],
                "Count": [dist.get("yes", 0), dist.get("no", 0), dist.get("maybe", 0)],
            }
        ).set_index("Answer")
        st.bar_chart(df, width="stretch")

    with right:
        st.markdown("### Trained Model & Architecture")
        load_time = model_info.get("load_time_seconds")
        load_time_label = f"{load_time:.2f}s" if load_time is not None else "Not loaded yet"
        st.markdown(
            f"- **Hugging Face Model:** [`{model_info['model_id']}`]({model_info['hub_url']})\n"
            f"- **Task:** {model_info['task']}\n"
            f"- **Dataset:** {model_info['dataset']}\n"
            f"- **Reward Function:** {model_info['reward_function']}\n"
            f"- **Inference Mode:** 100% Local (`transformers` + `torch`, zero external APIs)\n"
            f"- **Active Device / Dtype:** `{model_info.get('device') or 'pending'}` / "
            f"`{model_info.get('dtype') or 'pending'}`\n"
            f"- **Model Load Time:** {load_time_label}"
        )
        st.code(
            "Streamlit UI (frontend/app.py)\n"
            "      │ HTTP REST (JSON)\n"
            "      ▼\n"
            "FastAPI Backend (backend/main.py)\n"
            "  ├── Local HF Inference (tahabelachi/pubmedqa-grpo-qwen0.5b)\n"
            "  └── SQLite Persistence (data/pubmedqa.db)",
            language="text",
        )


def main() -> None:
    st.set_page_config(
        page_title="MedRL · PubMedQA Assistant",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    init_session_state()

    client, health, gen_config = render_sidebar()
    backend_online = health is not None

    st.markdown(
        """
        <div class="medrl-hero">
            <h1>🩺 MedRL — PubMedQA Medical Question Answering</h1>
            <p>
                Submit a biomedical research question and study abstract to get a grounded
                <strong>yes</strong>, <strong>no</strong>, or <strong>maybe</strong> verdict
                generated locally by our GRPO reinforcement-learning model
                (<code>tahabelachi/pubmedqa-grpo-qwen0.5b</code>).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_qa, tab_history, tab_analytics = st.tabs(
        ["🩺 Ask & Evaluate", "🗂️ Query History (SQLite)", "📊 Analytics & Model Info"]
    )

    with tab_qa:
        render_qa_tab(client, backend_online, gen_config)
    with tab_history:
        render_history_tab(client, backend_online)
    with tab_analytics:
        render_analytics_tab(client, backend_online)


if __name__ == "__main__":
    main()
