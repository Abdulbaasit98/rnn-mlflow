"""
Packages a trained run (identified by its MLflow run_id) into a servable
pyfunc model directory, wrapping the raw PyTorch model + vocabulary in
TextGeneratorModel so it can be served with `mlflow models serve` and
generate actual text over the /invocations endpoint.

Usage:
    python scripts/package_for_serving.py --run-id <run_id> --out serving_model
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow
import pandas as pd

from rnn_mlflow.generate_model import TextGeneratorModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="MLflow run_id from training")
    parser.add_argument("--out", default="serving_model",
                        help="Output directory for the servable model (default: %(default)s)")
    args = parser.parse_args()

    print(f"Downloading artifacts from run {args.run_id} ...")
    pytorch_model_dir = mlflow.artifacts.download_artifacts(
        run_id=args.run_id, artifact_path="model"
    )
    vocab_path = mlflow.artifacts.download_artifacts(
        run_id=args.run_id, artifact_path="vocab.json"
    )

    # An example input, so the saved model's REST API docs show callers
    # exactly what shape of request to send -- same idea as the
    # "dataframe_split" example payloads in the slides.
    input_example = pd.DataFrame([
        {"start_str": "ROMEO: ", "length": 100, "temperature": 0.8, "top_k": 10}
    ])

    print(f"Packaging as a servable pyfunc model at {args.out} ...")
    mlflow.pyfunc.save_model(
        path=args.out,
        python_model=TextGeneratorModel(),
        artifacts={
            "pytorch_model_dir": pytorch_model_dir,
            "vocab_path": vocab_path,
        },
        # Bundles our package source code into the saved model, so it's
        # self-contained and importable even when `mlflow models serve`
        # loads it in a completely fresh environment/machine.
        code_paths=[str(Path(__file__).resolve().parents[1] / "src" / "rnn_mlflow")],
        input_example=input_example,
    )
    print(f"Done. Serve with:\n  mlflow models serve -m {args.out} --no-conda")


if __name__ == "__main__":
    main()
