"""
Trains one CharLanguageModel (RNN, LSTM, or GRU) and logs the run to
MLflow: hyperparameters, training/validation loss over time, a perplexity
metric, and the trained model itself as an artifact.

Run once per architecture to compare them:
    python -m rnn_mlflow.train --cell-type rnn  --run-name rnn-baseline
    python -m rnn_mlflow.train --cell-type lstm --run-name lstm-baseline
    python -m rnn_mlflow.train --cell-type gru  --run-name gru-baseline

Then compare all three in the MLflow UI:
    mlflow ui
(opens at http://localhost:5000 -- the runs table lets you sort by
val_loss/perplexity and see all three side by side)

Why manual mlflow.log_param/log_metric instead of mlflow.autolog():
autolog() (seen in the slides for scikit-learn) works by hooking into
known library functions like model.fit() -- it doesn't know how to
instrument an arbitrary hand-written PyTorch training loop like this one.
For raw training loops, MLflow's documented pattern IS manual logging
inside the loop, which is what this script does.
"""
import argparse
import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn

from .data import Vocab, get_batch, load_text, train_val_split
from .models import CharLanguageModel

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "shakespeare.txt"


@torch.no_grad()
def estimate_val_loss(model, val_data, block_size, batch_size, device, eval_batches=10):
    """Averages loss over several random validation batches rather than
    just one, for a less noisy estimate -- a single batch's loss can
    swing a lot just from which random window of text it happened to
    sample."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    for _ in range(eval_batches):
        x, y = get_batch(val_data, block_size, batch_size, device)
        hidden = model.init_hidden(batch_size, device)
        out, _ = model(x, hidden)
        loss = loss_fn(out.view(-1, out.shape[-1]), y.view(-1))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = load_text(args.data)
    vocab = Vocab.from_text(text)
    data = torch.tensor(vocab.encode(text), dtype=torch.long)
    train_data, val_data = train_val_split(data, val_fraction=0.1)

    model = CharLanguageModel(
        vocab_size=vocab.size, hidden_size=args.hidden_size,
        num_layers=args.num_layers, cell_type=args.cell_type,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    mlflow.set_experiment("char-language-model-comparison")
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({
            "cell_type": args.cell_type,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "block_size": args.block_size,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "epochs": args.epochs,
            "vocab_size": vocab.size,
            "train_chars": len(train_data),
            "val_chars": len(val_data),
        })

        for epoch in range(args.epochs):
            hidden = model.init_hidden(args.batch_size, device)
            x, y = get_batch(train_data, args.block_size, args.batch_size, device)
            out, hidden = model(x, detach_hidden(hidden))
            loss = loss_fn(out.view(-1, out.shape[-1]), y.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (epoch + 1) % args.eval_interval == 0 or epoch == args.epochs - 1:
                val_loss = estimate_val_loss(
                    model, val_data, args.block_size, args.batch_size, device
                )
                # Perplexity = exp(loss) -- the standard evaluation metric
                # for language models. Intuitively: "on average, how many
                # equally-likely characters was the model choosing between
                # at each step?" Lower is better; a perplexity of 1 would
                # mean perfect, fully confident predictions.
                perplexity = torch.exp(torch.tensor(val_loss)).item()

                mlflow.log_metric("train_loss", loss.item(), step=epoch)
                mlflow.log_metric("val_loss", val_loss, step=epoch)
                mlflow.log_metric("val_perplexity", perplexity, step=epoch)

                print(f"[{args.cell_type}] epoch {epoch+1}/{args.epochs} "
                      f"train_loss={loss.item():.4f} val_loss={val_loss:.4f} "
                      f"perplexity={perplexity:.2f}")

        # Save the vocabulary alongside the model -- without it, nobody
        # (including our own serving wrapper) could turn the model's
        # output integers back into readable characters.
        vocab_path = Path("vocab.json")
        vocab_path.write_text(json.dumps(vocab.to_dict()))
        mlflow.log_artifact(str(vocab_path))
        vocab_path.unlink()

        mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")

        run_id = mlflow.active_run().info.run_id
        print(f"\nRun complete. run_id={run_id}")
        return run_id


def detach_hidden(hidden):
    """hidden is either a Tensor (RNN/GRU) or a (h, c) tuple (LSTM) --
    handle both without the training loop needing to know which."""
    if isinstance(hidden, tuple):
        return tuple(h.detach() for h in hidden)
    return hidden.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--cell-type", choices=["rnn", "lstm", "gru"], default="rnn")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--block-size", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=100)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
