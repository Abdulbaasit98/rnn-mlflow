"""
Character-level language model. One class, parameterized by cell_type,
rather than three separate near-duplicate classes -- this way RNN/LSTM/GRU
comparisons are guaranteed to differ ONLY in the recurrent cell, not in any
accidentally-drifted detail (embedding size, init, forward logic) between
copy-pasted classes. That's important for a fair comparison: if the classes
were hand-duplicated, a subtle difference between them would confound the
architecture comparison with an implementation difference.
"""
import torch
import torch.nn as nn

VALID_CELL_TYPES = ("rnn", "lstm", "gru")


class CharLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int = 1,
                 cell_type: str = "rnn"):
        super().__init__()
        if cell_type not in VALID_CELL_TYPES:
            raise ValueError(f"cell_type must be one of {VALID_CELL_TYPES}, got {cell_type!r}")

        self.cell_type = cell_type
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, hidden_size)

        # This is the ONLY line that differs between the three architectures.
        # nn.RNN: plain recurrence, prone to vanishing/exploding gradients
        #   over long sequences -- it has no mechanism to "choose" what to
        #   remember vs forget, it just recombines the previous hidden
        #   state with the new input every step.
        # nn.LSTM: adds a separate cell state plus input/forget/output
        #   gates, explicitly letting the network learn what to keep in
        #   memory over long spans -- this is the classic fix for vanilla
        #   RNN's vanishing gradient problem.
        # nn.GRU: a simplified LSTM (merges the cell state into the hidden
        #   state, uses 2 gates instead of 3) -- usually trains faster
        #   with fewer parameters, often comparable quality to LSTM.
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell_type]
        self.rnn = rnn_cls(hidden_size, hidden_size, num_layers, batch_first=True)

        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden):
        x = self.embedding(x)
        out, hidden = self.rnn(x, hidden)
        out = self.fc(out)
        return out, hidden

    def init_hidden(self, batch_size: int, device: str):
        # LSTM needs a (hidden, cell) TUPLE of states; RNN and GRU need
        # only a single hidden state tensor. This is the one place that
        # branches on cell_type outside the constructor.
        h = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        if self.cell_type == "lstm":
            c = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
            return (h, c)
        return h
