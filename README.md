# Character-Level Language Model: RNN vs LSTM vs GRU, tracked and served with MLflow

Extends a basic char-level Shakespeare text generator into a proper
comparison of three recurrent architectures, fully tracked with MLflow —
hyperparameters, training/validation loss, perplexity — and deployable as
a real REST API that generates text on demand.

## What changed from the original `rnn.py`

| Original | This version |
|---|---|
| One hardcoded RNN class | One parameterized `CharLanguageModel` supporting `rnn`/`lstm`/`gru` (`src/rnn_mlflow/models.py`) |
| Plain multinomial sampling only | Temperature scaling + top-k filtering (`src/rnn_mlflow/sampling.py`), fully unit tested |
| No train/val split | Proper held-out validation set + perplexity metric |
| Nothing tracked — just printed to console | Every run logged to MLflow: params, per-epoch train/val loss, perplexity, and the model itself |
| No way to reuse the trained model | Trained model + vocabulary loadable via MLflow, servable over a REST API |

## Project structure

```
src/rnn_mlflow/
├── data.py            # Vocab (encode/decode), train/val split, batching
├── models.py           # CharLanguageModel — one class, cell_type="rnn"/"lstm"/"gru"
├── sampling.py          # temperature + top-k sampling (pure functions, unit tested)
├── generate.py           # autoregressive generation loop
├── generate_model.py     # TextGeneratorModel — the custom mlflow.pyfunc.PythonModel for serving
└── train.py               # training loop with MLflow tracking

scripts/
└── package_for_serving.py  # wraps a trained run into a servable pyfunc model

tests/    # 31 tests covering data, models (all 3 cell types), sampling, generation
data/
└── shakespeare.txt   # the same tinyshakespeare dataset the original rnn.py expected
```

## Why RNN vs LSTM vs GRU is genuinely a different comparison, not just an API swap

They differ in exactly one place in the code (`models.py`'s single `rnn_cls` line),
but that one swap changes real behavior:
- **RNN**: no gating mechanism — just recombines previous hidden state with new
  input every step. Prone to vanishing gradients over long sequences (`block_size=200`
  here is already enough to see this in practice).
- **LSTM**: adds a separate cell state plus input/forget/output gates, letting the
  network explicitly learn what to keep vs. discard over long spans — the classic fix.
- **GRU**: a simplified LSTM (2 gates instead of 3, no separate cell state) —
  fewer parameters, usually trains faster, often comparable final quality.

A parameter-count sanity test (`tests/test_models.py`) confirms the expected
ordering: LSTM > GRU > RNN in recurrent parameter count, for identical `hidden_size`.

## Why manual MLflow logging instead of `mlflow.autolog()`

`autolog()` works by hooking into known library entry points like scikit-learn's
`model.fit()`. It has no way to instrument an arbitrary hand-written PyTorch training
loop like this one — for raw loops, MLflow's own documented pattern is exactly what
`train.py` does: `mlflow.log_param`/`log_metric` called explicitly inside the loop.

## Setup

```bash
pip install -r requirements.txt
```

`data/shakespeare.txt` is already included (the standard ~1.1MB tinyshakespeare
dataset, same one the original `rnn.py` was written for).

## Train and compare all three architectures

```bash
export PYTHONPATH=src   # Windows: set PYTHONPATH=src
python -m rnn_mlflow.train --cell-type rnn  --run-name rnn-run
python -m rnn_mlflow.train --cell-type lstm --run-name lstm-run
python -m rnn_mlflow.train --cell-type gru  --run-name gru-run
```

Default settings (`--epochs 1000 --hidden-size 128`) match the original
script's scale — this will take a while and produce genuinely readable
(if imperfect) Shakespeare-ish text. For a fast correctness check instead:
```bash
python -m rnn_mlflow.train --cell-type rnn --epochs 20 --hidden-size 32 --eval-interval 10
```

## Compare runs in the MLflow UI

```bash
mlflow ui
```
Open `http://localhost:5000` — the runs table lets you sort all three
architectures by `val_loss`/`val_perplexity` side by side, and plot loss
curves over training.

## Package a trained run for serving

```bash
python scripts/package_for_serving.py --run-id <run_id from training output> --out serving_model
```

This wraps the trained PyTorch model + its vocabulary in `TextGeneratorModel`
(a custom `mlflow.pyfunc.PythonModel`, following the same `load_context`/`predict`
pattern from the course slides) — necessary because serving the raw PyTorch
model directly would return next-character logits, not readable text.

## Serve it

```bash
mlflow models serve -m serving_model --no-conda -p 5001
```

```bash
curl http://127.0.0.1:5001/invocations -H 'Content-Type: application/json' -d '{
  "dataframe_split": {
    "columns": ["start_str", "length", "temperature", "top_k"],
    "data": [["ROMEO: ", 200, 0.8, 10]]
  }
}'
```
Returns `{"predictions": ["ROMEO: <generated text>"]}` — verified working
end to end (health check, `/invocations`, real generated text) before
shipping this project.

- `temperature` < 1.0 → more conservative/repetitive text; > 1.0 → more random
- `top_k` → restricts sampling to the k most likely next characters, preventing
  rare wildly-wrong draws from derailing generation (each character is generated
  conditioned on everything before it, so one bad draw compounds)

## Test

```bash
pytest tests/ -v
```
31 tests: vocabulary encode/decode, train/val split correctness, batch
shapes, model forward passes for all 3 cell types, hidden-state handling
(LSTM's tuple vs RNN/GRU's single tensor), sampling correctness (temperature
math, top-k filtering with deterministic edge cases), and end-to-end
generation.

## Known limitations (state honestly)

- `1000` default epochs is small by modern standards — expect recognizable
  word fragments and Shakespeare-like structure, not fully coherent text.
- Training here is single-batch-per-epoch (matching the original script's
  design), not a full pass over the dataset — more epochs substitute for this,
  but a proper multi-batch-per-epoch loop would be a reasonable next improvement.
- `mlflow.pytorch.log_model` is used with `serialization_format="pickle"`
  rather than the newer, safer `pt2` traced-graph format — necessary because
  our model's hidden-state signature varies by cell type (tuple for LSTM,
  single tensor for RNN/GRU), which doesn't trace cleanly. Pickle-based
  loading executes arbitrary code on load, so only load models from sources
  you trust (true of this project, since you're training them yourself).

## Future work

Multi-batch-per-epoch training (real epochs over the full dataset); a
validation-loss-based early stopping callback; attention or a small
Transformer as a fourth architecture to compare against; `mlflow.evaluate()`-
style batch evaluation reporting perplexity across the full validation set
rather than sampled batches.
