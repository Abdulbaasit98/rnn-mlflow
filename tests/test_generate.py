import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from rnn_mlflow.data import Vocab
from rnn_mlflow.generate import generate
from rnn_mlflow.models import CharLanguageModel


def make_tiny_model_and_vocab(cell_type="rnn"):
    text = "abcdefghijklmnopqrstuvwxyz "
    vocab = Vocab.from_text(text)
    model = CharLanguageModel(vocab.size, hidden_size=16, cell_type=cell_type)
    return model, vocab


def test_generate_returns_correct_length():
    model, vocab = make_tiny_model_and_vocab()
    result = generate(model, vocab, start_str="a", length=50)
    # start_str (1 char) + 50 generated chars
    assert len(result) == 51


def test_generate_output_starts_with_seed():
    model, vocab = make_tiny_model_and_vocab()
    result = generate(model, vocab, start_str="hello", length=20)
    assert result.startswith("hello")


def test_generate_only_produces_known_vocabulary_characters():
    """Every character in the output must be one the vocab actually
    knows -- if this ever failed, it would mean the model's output
    indices are somehow out of range of the vocabulary it was built with."""
    model, vocab = make_tiny_model_and_vocab()
    result = generate(model, vocab, start_str="a", length=100)
    for ch in result:
        assert ch in vocab.stoi, f"Generated character {ch!r} not in vocabulary"


def test_generate_works_for_all_cell_types():
    for cell_type in ["rnn", "lstm", "gru"]:
        model, vocab = make_tiny_model_and_vocab(cell_type=cell_type)
        result = generate(model, vocab, start_str="a", length=30)
        assert len(result) == 31


def test_low_temperature_top_k_one_is_deterministic():
    """With top_k=1, generation should be fully deterministic (always
    picks the single most likely character) -- running it twice on the
    same untrained-but-fixed model should give IDENTICAL output."""
    model, vocab = make_tiny_model_and_vocab()
    torch.manual_seed(0)
    result1 = generate(model, vocab, start_str="a", length=40, top_k=1)
    result2 = generate(model, vocab, start_str="a", length=40, top_k=1)
    assert result1 == result2
