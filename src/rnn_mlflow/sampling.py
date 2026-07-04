"""
Sampling strategies for turning a model's output logits into an actual
next character. The original rnn.py used plain multinomial sampling from
raw softmax probabilities -- equivalent to temperature=1.0 with no
filtering. That's the most "random" reasonable choice and tends to produce
text that wanders and occasionally picks bizarre low-probability
characters. Two standard improvements:

1. TEMPERATURE scales the logits before softmax:
     - temperature < 1.0 sharpens the distribution (more confident,
       more repetitive/conservative text -- pushes toward the model's
       single most-likely continuation)
     - temperature > 1.0 flattens it (more random, more creative but
       more likely to produce nonsense)
     - temperature == 1.0 is the original unmodified behavior

2. TOP-K restricts sampling to only the k highest-probability characters,
   zeroing out the (very long) tail of implausible ones before sampling.
   This prevents the rare case where an unlucky low-probability draw
   picks a wildly wrong character that then derails the rest of the
   generation (since each new character is generated conditioned on all
   previous ones -- one bad draw can compound).

These are implemented as pure functions on logit tensors (not tied to any
specific model), so they're testable in isolation with synthetic logits.
"""
import torch
import torch.nn.functional as F


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return logits / temperature


def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Sets every logit outside the top k to -inf, so softmax assigns
    them zero probability. k=0 or k >= vocab_size means "no filtering."""
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    top_k_values, _ = torch.topk(logits, k)
    threshold = top_k_values[..., -1, None]
    return torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)


def sample_next_token(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0) -> int:
    """logits: shape (vocab_size,) -- raw model output for one position.
    Returns a single sampled token id."""
    logits = apply_temperature(logits, temperature)
    logits = apply_top_k(logits, top_k)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())
