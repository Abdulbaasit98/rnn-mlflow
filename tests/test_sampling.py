"""
Tests using hand-constructed logits where we know the correct answer,
same philosophy as the earlier optical-flow/density-estimator tests:
prove the implementation against cases with a known right answer.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from rnn_mlflow.sampling import apply_temperature, apply_top_k, sample_next_token


def test_temperature_one_is_identity():
    logits = torch.tensor([1.0, 2.0, 3.0])
    result = apply_temperature(logits, 1.0)
    assert torch.allclose(result, logits)


def test_low_temperature_sharpens_distribution():
    """Lower temperature should make the gap between logits LARGER
    (dividing by a number < 1 multiplies the spread)."""
    logits = torch.tensor([1.0, 2.0])
    sharp = apply_temperature(logits, 0.5)
    original_gap = (logits[1] - logits[0]).item()
    sharp_gap = (sharp[1] - sharp[0]).item()
    assert sharp_gap > original_gap


def test_high_temperature_flattens_distribution():
    logits = torch.tensor([1.0, 2.0])
    flat = apply_temperature(logits, 2.0)
    original_gap = (logits[1] - logits[0]).item()
    flat_gap = (flat[1] - flat[0]).item()
    assert flat_gap < original_gap


def test_zero_temperature_raises():
    logits = torch.tensor([1.0, 2.0])
    try:
        apply_temperature(logits, 0.0)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_top_k_keeps_only_k_highest():
    logits = torch.tensor([5.0, 1.0, 9.0, 3.0, 2.0])
    filtered = apply_top_k(logits, k=2)
    # only indices 2 (value 9.0) and 0 (value 5.0) should survive
    finite_mask = filtered != float("-inf")
    assert finite_mask.sum().item() == 2
    assert filtered[2] == 9.0
    assert filtered[0] == 5.0
    assert filtered[1] == float("-inf")


def test_top_k_zero_means_no_filtering():
    logits = torch.tensor([5.0, 1.0, 9.0])
    filtered = apply_top_k(logits, k=0)
    assert torch.equal(filtered, logits)


def test_top_k_larger_than_vocab_means_no_filtering():
    logits = torch.tensor([5.0, 1.0])
    filtered = apply_top_k(logits, k=100)
    assert torch.equal(filtered, logits)


def test_sample_next_token_respects_top_k_one_is_deterministic():
    """top_k=1 should ALWAYS pick the single highest-logit token,
    regardless of randomness -- this is the strongest possible test of
    correctness, since there's no probabilistic wiggle room."""
    logits = torch.tensor([1.0, 9.0, 2.0, 0.5])
    for _ in range(20):
        token = sample_next_token(logits, temperature=1.0, top_k=1)
        assert token == 1  # index of the max value (9.0)


def test_sample_next_token_never_picks_filtered_out_tokens():
    """With top_k=2, repeated sampling should NEVER produce index 1 or 3
    (the two lowest logits), across many draws."""
    logits = torch.tensor([5.0, 0.1, 9.0, 0.2])
    seen = set()
    for _ in range(200):
        seen.add(sample_next_token(logits, temperature=1.0, top_k=2))
    assert seen.issubset({0, 2})
    assert len(seen) > 0  # sanity: we actually sampled something


def test_sample_next_token_returns_valid_index():
    logits = torch.randn(50)
    for _ in range(30):
        token = sample_next_token(logits, temperature=0.8, top_k=10)
        assert 0 <= token < 50
