"""tests/test_judges.py — Unit tests for multi-judge protocol."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from src.judges import (
    cohen_kappa, kappa_matrix, interpret_kappa,
    SimulatedJudge, run_multijudge_protocol,
    GPT4O_JUDGE, LLAMA_JUDGE, HUMAN_JUDGE,
)

def test_kappa_perfect():
    labels = [True, False, True, False, True]
    assert abs(cohen_kappa(labels, labels) - 1.0) < 1e-9

def test_kappa_chance():
    rng = np.random.default_rng(0)
    a = list(rng.integers(0, 2, 200).astype(bool))
    b = list(rng.integers(0, 2, 200).astype(bool))
    k = cohen_kappa(a, b)
    assert -0.30 < k < 0.30  # near zero for random labels

def test_kappa_symmetric():
    a = [True, False, True, True, False]
    b = [True, True,  False, True, False]
    assert abs(cohen_kappa(a, b) - cohen_kappa(b, a)) < 1e-9

def test_kappa_matrix_diagonal():
    labels = {"A": [True, False, True], "B": [False, True, True]}
    mat, names = kappa_matrix(labels)
    assert abs(mat[0, 0] - 1.0) < 1e-9
    assert abs(mat[1, 1] - 1.0) < 1e-9

def test_interpret_kappa():
    assert "Perfect" in interpret_kappa(0.95) or "perfect" in interpret_kappa(0.95)
    assert "Substantial" in interpret_kappa(0.75)
    assert "Moderate" in interpret_kappa(0.50)
    assert "Fair" in interpret_kappa(0.30)

def test_simulated_judge_output_type():
    j = SimulatedJudge("test", accuracy=0.85, seed=42)
    rec = j.judge("Sydney is the capital.", "Canberra is the capital.", True)
    assert isinstance(rec.is_hallucinated, bool)
    assert 0.0 <= rec.confidence <= 1.0

def test_multijudge_protocol_keys():
    outputs = ["Sydney is capital."] * 5 + ["Canberra is capital."] * 5
    refs    = ["Canberra is the capital of Australia."] * 10
    gt      = [True] * 5 + [False] * 5
    result  = run_multijudge_protocol(outputs, refs, gt)
    assert "kappa_matrix" in result
    assert "judge_names" in result
    assert len(result["judge_names"]) == 3

def test_multijudge_kappa_reasonable():
    rng = np.random.default_rng(42)
    N = 50
    gt = list(rng.integers(0, 2, N).astype(bool))
    outputs = [("Sydney is capital." if g else "Canberra is capital.") for g in gt]
    refs    = ["Canberra is the capital of Australia."] * N
    result  = run_multijudge_protocol(outputs, refs, gt)
    mat = np.array(result["kappa_matrix"])
    for i in range(3):
        for j in range(3):
            assert -1.0 <= mat[i, j] <= 1.0
