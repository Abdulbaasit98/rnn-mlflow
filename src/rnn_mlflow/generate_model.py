"""
A custom MLflow pyfunc model (mlflow.pyfunc.PythonModel), following the
exact pattern from the "Custom models" slides:
    load_context() -- loads artifacts when mlflow.pyfunc.load_model() is called
    predict()      -- takes model input and performs user-defined evaluation

Why we need this instead of just serving the raw PyTorch model directly:
`mlflow models serve` on a raw pytorch flavor would accept a tensor and
return raw next-character LOGITS -- not useful to an API caller, who wants
actual generated text back. This wrapper is what makes "give me a starting
string" -> "get generated text back" possible over a REST API, by bundling
the trained model, sampling logic, and vocabulary together behind one
predict() call.
"""
import json

import mlflow.pyfunc
import mlflow.pytorch
import pandas as pd
import torch

from .data import Vocab
from .generate import generate


class TextGeneratorModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # context.artifacts is a dict of {name: local_path}, populated
        # from whatever we pass as `artifacts=` to mlflow.pyfunc.save_model
        # -- these are downloaded/copied automatically by MLflow before
        # load_context runs, so context.artifacts[...] is always a real
        # local path by the time we get here, whether we're running
        # locally or after `mlflow models serve` loaded this on another
        # machine entirely.
        self.model = mlflow.pytorch.load_model(context.artifacts["pytorch_model_dir"])
        self.model.eval()

        with open(context.artifacts["vocab_path"]) as f:
            self.vocab = Vocab.from_dict(json.load(f))

        self.device = "cpu"

    def predict(self, context, model_input):
        """model_input arrives as a pandas DataFrame (the standard MLflow
        pyfunc convention -- this is what makes it compatible with the
        dataframe_split / dataframe_records JSON formats from the slides).
        Expected columns: start_str (required), length, temperature, top_k
        (all optional, with sensible defaults applied per-row)."""
        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)

        results = []
        for _, row in model_input.iterrows():
            start_str = row["start_str"]
            length = int(row["length"]) if "length" in row and pd.notna(row["length"]) else 200
            temperature = float(row["temperature"]) if "temperature" in row and pd.notna(row["temperature"]) else 1.0
            top_k = int(row["top_k"]) if "top_k" in row and pd.notna(row["top_k"]) else 0

            text = generate(
                self.model, self.vocab, start_str=start_str,
                length=length, temperature=temperature, top_k=top_k,
                device=self.device,
            )
            results.append(text)

        return pd.Series(results)
