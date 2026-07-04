import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from rnn_mlflow.models import CharLanguageModel, VALID_CELL_TYPES


@pytest.mark.parametrize("cell_type", VALID_CELL_TYPES)
def test_forward_pass_output_shape(cell_type):
    vocab_size, hidden_size, batch_size, seq_len = 30, 16, 4, 10
    model = CharLanguageModel(vocab_size, hidden_size, cell_type=cell_type)
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    hidden = model.init_hidden(batch_size, device="cpu")

    out, hidden_out = model(x, hidden)

    assert out.shape == (batch_size, seq_len, vocab_size)


@pytest.mark.parametrize("cell_type", VALID_CELL_TYPES)
def test_hidden_state_shape_matches_init(cell_type):
    vocab_size, hidden_size, batch_size = 20, 12, 3
    model = CharLanguageModel(vocab_size, hidden_size, num_layers=2, cell_type=cell_type)
    x = torch.randint(0, vocab_size, (batch_size, 5))
    hidden = model.init_hidden(batch_size, device="cpu")

    _, hidden_out = model(x, hidden)

    if cell_type == "lstm":
        assert isinstance(hidden_out, tuple) and len(hidden_out) == 2
        for h in hidden_out:
            assert h.shape == (2, batch_size, hidden_size)
    else:
        assert hidden_out.shape == (2, batch_size, hidden_size)


def test_invalid_cell_type_raises():
    with pytest.raises(ValueError, match="cell_type"):
        CharLanguageModel(vocab_size=10, hidden_size=8, cell_type="transformer")


def test_lstm_init_hidden_returns_tuple_others_dont():
    """Explicit check of the one place the three architectures genuinely
    diverge in usage: LSTM needs (h, c), RNN/GRU need just h."""
    lstm = CharLanguageModel(10, 8, cell_type="lstm")
    rnn = CharLanguageModel(10, 8, cell_type="rnn")
    gru = CharLanguageModel(10, 8, cell_type="gru")

    assert isinstance(lstm.init_hidden(2, "cpu"), tuple)
    assert isinstance(rnn.init_hidden(2, "cpu"), torch.Tensor)
    assert isinstance(gru.init_hidden(2, "cpu"), torch.Tensor)


def test_different_cell_types_have_different_parameter_counts():
    """Sanity check on the well-known relationship: for equal
    hidden_size, LSTM has ~4x the recurrent parameters of RNN (4 gates'
    worth of weights) and GRU has ~3x (3 gates). If this relationship
    doesn't hold, something is wrong with how the cells are constructed."""
    vocab_size, hidden_size = 65, 128
    rnn = CharLanguageModel(vocab_size, hidden_size, cell_type="rnn")
    gru = CharLanguageModel(vocab_size, hidden_size, cell_type="gru")
    lstm = CharLanguageModel(vocab_size, hidden_size, cell_type="lstm")

    def rnn_param_count(model):
        return sum(p.numel() for p in model.rnn.parameters())

    rnn_params = rnn_param_count(rnn)
    gru_params = rnn_param_count(gru)
    lstm_params = rnn_param_count(lstm)

    assert gru_params > rnn_params
    assert lstm_params > gru_params
