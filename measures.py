"""Your generalization measures go here.

A measure is a function of a trained model that returns one number, where a HIGHER
number should mean WORSE generalization. It may look at the weights, at the training
data, at the model's own outputs — anything except the validation set.

    def my_measure(ckpt):
        ...
        return float(...)

    MEASURES = {..., "my_measure": my_measure}

`ckpt` is the dict saved by train.py: state_dict, config, hparams, n_params, train_loss.
Call load_model(ckpt) if you need a runnable model, and train_batches() if you need
training data to run it on.

The two below are the trivial baselines from the paper. They are here to show the shape
of the thing and to give score.py something to print; both are expected to be poor.
"""
import os

import torch

from train_common import GPTConfig, GPT, DataLoader
import paths

SEQ_LEN = 2048


def load_model(ckpt, device="cuda"):
    """Rebuild the model from a checkpoint and load its weights.

    init_weights() runs first even though the values are immediately overwritten: it
    builds the rotary buffers on the right device and puts the embeddings in bfloat16,
    which is the dtype layout the model was trained in and the one attention expects.
    """
    with torch.device("meta"):
        model = GPT(GPTConfig(**ckpt["config"]))
    model.to_empty(device=device)
    model.init_weights()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def train_batches(batch_size=8, device="cuda", seed=0):
    """A loader over the TRAINING set. There is deliberately no validation equivalent."""
    return DataLoader(paths.TRAIN_FILE, batch_size, SEQ_LEN, device=device, seed=seed)


def n_params(ckpt):
    return float(ckpt["n_params"])


def weight_norm(ckpt):
    """Sum of squared Frobenius norms over the transformer blocks."""
    total = 0.0
    for name, w in ckpt["state_dict"].items():
        if name.startswith("transformer.h") and w.ndim == 2:
            total += w.float().pow(2).sum().item()
    return total


MEASURES = {
    "n_params": n_params,
    "weight_norm": weight_norm,
}
