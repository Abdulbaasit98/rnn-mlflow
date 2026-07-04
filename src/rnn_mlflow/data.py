"""
Character-level text data handling: build a vocabulary, encode/decode
between text and integer tensors, and produce train/validation batches.

Extracted from the original rnn.py into its own module so it can be reused
identically by train.py (for all three architectures) and by the served
model (which needs the exact same vocabulary to decode predictions back
into text -- a mismatch here would silently produce garbage output).
"""
from dataclasses import dataclass

import torch


@dataclass
class Vocab:
    """Holds the character<->integer mapping. Saved alongside a trained
    model so inference can encode/decode consistently with training --
    the vocabulary is data-dependent (built from whatever text file was
    used), so it can't be hardcoded or assumed."""
    chars: list
    stoi: dict
    itos: dict

    @property
    def size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def to_dict(self) -> dict:
        """For saving alongside a model artifact (JSON-serializable)."""
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls.from_text("".join(d["chars"]), _chars_override=d["chars"])

    @classmethod
    def from_text(cls, text: str, _chars_override=None) -> "Vocab":
        chars = _chars_override if _chars_override is not None else sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        return cls(chars=chars, stoi=stoi, itos=itos)


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def train_val_split(data: torch.Tensor, val_fraction: float = 0.1):
    """Held-out validation split, same idea as the diabetes project's
    train_test_split -- we need a validation loss to actually compare
    RNN vs LSTM vs GRU fairly, rather than just eyeballing generated text.
    Held out from the END of the text (not shuffled) since this is
    sequential data -- shuffling would let the model "peek" at
    near-future context during training, inflating validation performance."""
    n = len(data)
    split = int(n * (1 - val_fraction))
    return data[:split], data[split:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    """Same batching logic as the original rnn.py, extracted so both
    training and validation-loss computation use an identical method."""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
