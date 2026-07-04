import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from rnn_mlflow.data import Vocab, get_batch, train_val_split


def test_vocab_encode_decode_roundtrip():
    text = "hello world"
    vocab = Vocab.from_text(text)
    encoded = vocab.encode(text)
    decoded = vocab.decode(encoded)
    assert decoded == text


def test_vocab_size_matches_unique_chars():
    text = "aabbbcccc"
    vocab = Vocab.from_text(text)
    assert vocab.size == 3  # a, b, c


def test_vocab_to_dict_from_dict_roundtrip():
    text = "the quick brown fox"
    vocab = Vocab.from_text(text)
    restored = Vocab.from_dict(vocab.to_dict())
    assert restored.chars == vocab.chars
    assert restored.encode("fox") == vocab.encode("fox")


def test_train_val_split_sizes():
    data = torch.arange(1000)
    train, val = train_val_split(data, val_fraction=0.1)
    assert len(train) == 900
    assert len(val) == 100


def test_train_val_split_is_sequential_not_shuffled():
    """Validation data must be the LAST chunk of the original sequence,
    not a random sample -- shuffling would leak future context into
    what's supposed to be held-out data."""
    data = torch.arange(100)
    train, val = train_val_split(data, val_fraction=0.2)
    assert torch.equal(train, torch.arange(80))
    assert torch.equal(val, torch.arange(80, 100))


def test_get_batch_shapes():
    data = torch.arange(500)
    x, y = get_batch(data, block_size=20, batch_size=8, device="cpu")
    assert x.shape == (8, 20)
    assert y.shape == (8, 20)


def test_get_batch_y_is_x_shifted_by_one():
    """y should always be x shifted forward by one position -- that's
    the entire supervised-learning signal for next-character prediction.
    Get this wrong and the model trains on a meaningless task."""
    data = torch.arange(500)
    x, y = get_batch(data, block_size=10, batch_size=4, device="cpu")
    for i in range(4):
        # y[i] should equal x[i] shifted by 1, EXCEPT we can't directly
        # compare across the batch boundary -- instead verify the
        # relationship holds for each individually sampled window by
        # checking consecutive values increment by 1 (since data is
        # torch.arange, x[i] and y[i] are both consecutive integer runs).
        assert torch.equal(y[i][:-1], x[i][1:])
