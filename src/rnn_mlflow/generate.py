"""
Autoregressive text generation: repeatedly predict the next character,
sample one (using the strategies in sampling.py), feed it back in, repeat.
"""
import torch

from .data import Vocab
from .models import CharLanguageModel
from .sampling import sample_next_token


@torch.no_grad()
def generate(model: CharLanguageModel, vocab: Vocab, start_str: str,
             length: int = 300, temperature: float = 1.0, top_k: int = 0,
             device: str = "cpu") -> str:
    model.eval()
    input_ids = torch.tensor(vocab.encode(start_str), dtype=torch.long).unsqueeze(0).to(device)
    hidden = model.init_hidden(1, device)

    output_str = start_str
    for _ in range(length):
        out, hidden = model(input_ids, hidden)
        next_logits = out[0, -1, :]  # logits for the last position only
        next_id = sample_next_token(next_logits, temperature=temperature, top_k=top_k)
        output_str += vocab.itos[next_id]
        input_ids = torch.tensor([[next_id]], dtype=torch.long).to(device)

    return output_str
