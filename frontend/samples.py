"""Curated PubMedQA sample cases for quick testing and live demonstrations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PubMedQASample:
    """A representative PubMedQA question-context pair with optional ground truth."""

    title: str
    question: str
    context: str
    ground_truth: str  # "yes", "no", or "maybe"


SAMPLE_CASES: list[PubMedQASample] = [
    PubMedQASample(
        title="Mitochondria & Programmed Cell Death (PubMedQA — Yes)",
        question=(
            "Do mitochondria play a role in remodelling lace plant leaves "
            "during programmed cell death?"
        ),
        context=(
            "Programmed cell death (PCD) is the regulated death of cells within an organism. "
            "The lace plant (Aponogeton madagascariensis) produces perforations in its leaves "
            "through PCD. The leaves of the plant consist of a latticework of longitudinal and "
            "transverse veins enclosing areoles. PCD occurs in the cells at the center of these "
            "areoles and progresses outwards, stopping approximately five cells from the vasculature. "
            "Fluorescence microscopy and membrane potential assays demonstrated that mitochondria "
            "aggregated around the nucleus and exhibited decreased membrane potential during early "
            "PCD stages, while cyclosporine A inhibition of mitochondrial permeability transition "
            "significantly reduced perforation formation."
        ),
        ground_truth="yes",
    ),
    PubMedQASample(
        title="Aspirin in Primary CVD Prevention (Clinical Trial — No)",
        question=(
            "Does daily low-dose aspirin significantly reduce primary cardiovascular "
            "disease events in healthy older adults without prior CVD?"
        ),
        context=(
            "In a large randomized, double-blind, placebo-controlled trial involving 19,114 "
            "community-dwelling healthy older adults without established cardiovascular disease, "
            "participants were assigned to receive 100 mg of enteric-coated aspirin daily or placebo. "
            "Over a median follow-up of 4.7 years, the rate of cardiovascular disease was 10.7 events "
            "per 1,000 person-years in the aspirin group versus 11.3 events per 1,000 person-years in "
            "the placebo group (hazard ratio, 0.95; 95% CI, 0.83 to 1.08; P = 0.44). Major hemorrhage "
            "was significantly higher with aspirin (8.6 vs 6.2 events per 1,000 person-years; P < 0.001). "
            "Daily low-dose aspirin did not yield a statistically significant reduction in primary "
            "cardiovascular events and increased bleeding risk."
        ),
        ground_truth="no",
    ),
    PubMedQASample(
        title="Vitamin D & Hip Fracture Risk (Meta-Analysis — Maybe)",
        question=(
            "Does vitamin D monotherapy consistently prevent hip fractures in "
            "community-dwelling older adults?"
        ),
        context=(
            "A systematic review and meta-analysis assessed randomized controlled trials evaluating "
            "vitamin D supplementation for fracture prevention in adults aged 65 years and older. "
            "Pooled estimates showed modest benefit when vitamin D was co-administered with calcium "
            "in institutionalized patients with severe baseline deficiency, whereas trials testing "
            "vitamin D monotherapy in community-dwelling cohorts reported mixed and statistically "
            "inconclusive results (relative risk 1.06; 95% CI, 0.92 to 1.22). Heterogeneity in dosing "
            "regimens, baseline 25-hydroxyvitamin D levels, and adherence prevents a definitive "
            "conclusion regarding vitamin D alone in the general elderly population."
        ),
        ground_truth="maybe",
    ),
    PubMedQASample(
        title="Early Antibiotics in Sepsis Outcomes (Cohort Study — Yes)",
        question=(
            "Is early administration of broad-spectrum intravenous antibiotics associated "
            "with reduced in-hospital mortality in septic shock?"
        ),
        context=(
            "A multicenter retrospective cohort study analyzed 35,000 adult emergency department "
            "patients presenting with sepsis and septic shock across 21 hospitals. Each 1-hour delay "
            "in antimicrobial administration after triage was associated with an adjusted odds ratio "
            "of 1.09 (95% CI, 1.05 to 1.13; P < 0.001) for in-hospital mortality, with the steepest "
            "increase observed among patients in septic shock. Administering broad-spectrum "
            "antibiotics within the first hour significantly improved survival."
        ),
        ground_truth="yes",
    ),
    PubMedQASample(
        title="Routine Arthroscopy for Knee Osteoarthritis (RCT — No)",
        question=(
            "Does arthroscopic debridement provide superior pain relief compared with "
            "placebo surgery in patients with knee osteoarthritis?"
        ),
        context=(
            "A randomized placebo-controlled trial assigned 180 patients with osteoarthritis of "
            "the knee to receive arthroscopic debridement, arthroscopic lavage, or a sham placebo "
            "procedure. Pain and physical function scores were evaluated over 24 months by assessors "
            "blinded to treatment allocation. At no follow-up point did either arthroscopic group "
            "report significantly less pain or better knee function than the placebo group "
            "(mean difference at 24 months: -1.2 points; 95% CI, -6.5 to 4.1; P = 0.65). "
            "The findings do not support routine arthroscopic debridement for knee osteoarthritis."
        ),
        ground_truth="no",
    ),
]
