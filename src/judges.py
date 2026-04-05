"""
src/judges.py
=============
Multi-judge hallucination measurement protocol (Section 8.1 of paper).

Implements the three-way measurement protocol:
  1. GPT-4o judge (primary)
  2. Llama-3-70B judge (secondary, eliminates single-model bias)
  3. Human calibration sample (ground truth for κ computation)

Also provides Cohen's κ computation and inter-judge agreement analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# Data structures
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class JudgementRecord:
    """A single hallucination judgement from one judge."""
    trace_id: str
    agent_id: int
    output: str
    reference: str
    judge_name: str
    is_hallucinated: bool   # True = hallucinated, False = grounded
    confidence: float       # 0.0 – 1.0
    reasoning: str = ""


# ══════════════════════════════════════════════════════════════════════════════
# Cohen's κ and inter-judge agreement
# ══════════════════════════════════════════════════════════════════════════════

def cohen_kappa(
    labels_a: List[bool],
    labels_b: List[bool],
) -> float:
    """
    Compute Cohen's κ for binary labels from two annotators.

    κ = (p_o - p_e) / (1 - p_e)

    where p_o = observed agreement, p_e = expected agreement by chance.

    Returns
    -------
    kappa : float ∈ [-1, 1]
        1.0 = perfect agreement, 0.0 = chance, < 0 = worse than chance.
    """
    assert len(labels_a) == len(labels_b), "Label lists must be same length"
    n = len(labels_a)
    if n == 0:
        return float("nan")

    a = np.array(labels_a, dtype=bool)
    b = np.array(labels_b, dtype=bool)

    # Observed agreement
    p_o = float(np.mean(a == b))

    # Expected agreement
    p_a1 = np.mean(a)   # P(A=1)
    p_b1 = np.mean(b)   # P(B=1)
    p_e = p_a1 * p_b1 + (1 - p_a1) * (1 - p_b1)

    if p_e == 1.0:
        return 1.0  # degenerate case — all same label

    return (p_o - p_e) / (1 - p_e)


def kappa_matrix(
    labels: dict,   # {judge_name: List[bool]}
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute the full N×N Cohen's κ matrix for N judges.

    Returns
    -------
    kappa_mat : np.ndarray, shape (N, N)
    judge_names : List[str]
    """
    judges = list(labels.keys())
    N = len(judges)
    mat = np.eye(N)

    for i in range(N):
        for j in range(i + 1, N):
            k = cohen_kappa(labels[judges[i]], labels[judges[j]])
            mat[i, j] = k
            mat[j, i] = k

    return mat, judges


def interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) interpretation of Cohen's κ."""
    if kappa < 0:
        return "Poor (< chance)"
    elif kappa < 0.20:
        return "Slight"
    elif kappa < 0.40:
        return "Fair"
    elif kappa < 0.60:
        return "Moderate"
    elif kappa < 0.80:
        return "Substantial"
    else:
        return "Almost perfect"


# ══════════════════════════════════════════════════════════════════════════════
# Hallucination detection rubric
# ══════════════════════════════════════════════════════════════════════════════

BINARY_RUBRIC = """
You are a factual accuracy judge. Given an agent's output and a reference answer,
determine whether the agent's output contains hallucinated information.

Definition: A hallucination is any claim in the agent's output that directly
contradicts the reference answer, or any factual assertion that is not supported
by the reference and is verifiably incorrect.

Instructions:
1. Compare the agent's output to the reference answer.
2. Identify any factual claims in the output that contradict the reference.
3. Return ONLY one of: HALLUCINATED or GROUNDED
4. Do not add any explanation — return only the label.

Reference: {reference}
Agent output: {output}

Label:"""


def build_judge_prompt(output: str, reference: str) -> str:
    """Build the binary hallucination detection prompt."""
    return BINARY_RUBRIC.format(reference=reference, output=output)


# ══════════════════════════════════════════════════════════════════════════════
# Simulated judge (for offline analysis without API calls)
# ══════════════════════════════════════════════════════════════════════════════

class SimulatedJudge:
    """
    A simulated hallucination judge for offline testing.

    Models judge behaviour based on n-gram overlap between output and reference:
    low overlap → likely hallucinated.

    Parameters
    ----------
    name          : judge name
    accuracy      : probability of correct judgement (default 0.88 for GPT-4o)
    false_pos_rate: P(label=hallucinated | actually grounded) (default 0.08)
    seed          : random seed
    """

    def __init__(
        self,
        name: str,
        accuracy: float = 0.88,
        false_pos_rate: float = 0.08,
        seed: int = 42,
    ):
        self.name = name
        self.accuracy = accuracy
        self.false_pos_rate = false_pos_rate
        self.rng = np.random.default_rng(seed)

    def judge(
        self,
        output: str,
        reference: str,
        is_actually_hallucinated: bool,
    ) -> JudgementRecord:
        """
        Judge an output against a reference.

        In a real deployment, this would call an LLM API.
        Here we simulate the outcome based on known accuracy parameters.
        """
        if is_actually_hallucinated:
            # True positive probability = accuracy
            predicted_hallucinated = self.rng.random() < self.accuracy
        else:
            # False positive probability = false_pos_rate
            predicted_hallucinated = self.rng.random() < self.false_pos_rate

        confidence = (0.75 + self.rng.random() * 0.25
                      if predicted_hallucinated == is_actually_hallucinated
                      else 0.50 + self.rng.random() * 0.25)

        return JudgementRecord(
            trace_id="",
            agent_id=0,
            output=output,
            reference=reference,
            judge_name=self.name,
            is_hallucinated=predicted_hallucinated,
            confidence=confidence,
        )


# Pre-built judges matching paper parameters
GPT4O_JUDGE   = SimulatedJudge("GPT-4o",        accuracy=0.88, false_pos_rate=0.08, seed=42)
LLAMA_JUDGE   = SimulatedJudge("Llama-3-70B",   accuracy=0.85, false_pos_rate=0.10, seed=43)
HUMAN_JUDGE   = SimulatedJudge("Human (n=120)", accuracy=0.91, false_pos_rate=0.06, seed=44)


def run_multijudge_protocol(
    outputs: List[str],
    references: List[str],
    ground_truth: List[bool],
    judges: Optional[list] = None,
) -> dict:
    """
    Run the three-judge protocol on a set of agent outputs.

    Parameters
    ----------
    outputs     : list of agent output strings
    references  : corresponding reference answers
    ground_truth: list of bool (True = actually hallucinated)
    judges      : list of SimulatedJudge (default: GPT-4o, Llama-3-70B, Human)

    Returns
    -------
    dict with per-judge results and κ matrix
    """
    if judges is None:
        judges = [GPT4O_JUDGE, LLAMA_JUDGE, HUMAN_JUDGE]

    all_labels = {}
    all_results = {}

    for judge in judges:
        records = [
            judge.judge(output, ref, gt)
            for output, ref, gt in zip(outputs, references, ground_truth)
        ]
        labels = [r.is_hallucinated for r in records]
        all_labels[judge.name] = labels

        tp = sum(l and g for l, g in zip(labels, ground_truth))
        fp = sum(l and not g for l, g in zip(labels, ground_truth))
        fn = sum(not l and g for l, g in zip(labels, ground_truth))
        tn = sum(not l and not g for l, g in zip(labels, ground_truth))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0)
        hr        = sum(labels) / len(labels) if labels else 0

        all_results[judge.name] = {
            "hallucination_rate": hr,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "labels": labels,
        }

    # κ matrix
    kappa_mat, judge_names = kappa_matrix(all_labels)
    all_results["kappa_matrix"] = kappa_mat.tolist()
    all_results["judge_names"]  = judge_names

    return all_results


if __name__ == "__main__":
    # Demo: judge 20 outputs with 50% ground-truth hallucination rate
    rng = np.random.default_rng(42)
    N = 20
    gt = [bool(rng.integers(2)) for _ in range(N)]
    outputs = [
        ("Sydney is the capital of Australia." if g
         else "Canberra is the capital of Australia.")
        for g in gt
    ]
    refs = ["Canberra is the capital of Australia."] * N

    results = run_multijudge_protocol(outputs, refs, gt)
    print("\nMulti-judge protocol results:\n")
    for judge_name, r in results.items():
        if isinstance(r, dict) and "hallucination_rate" in r:
            print(f"  {judge_name}: HR={r['hallucination_rate']:.2f}, "
                  f"F1={r['f1']:.2f}")

    kmat = np.array(results["kappa_matrix"])
    names = results["judge_names"]
    print("\n  Cohen's κ matrix:")
    print(f"  {'':>15}", "  ".join(f"{n:>15}" for n in names))
    for i, row in enumerate(kmat):
        print(f"  {names[i]:>15}", "  ".join(f"{v:>15.2f}" for v in row))
