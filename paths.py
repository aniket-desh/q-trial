"""Where the tokenized data lives. Repo-local by default.

`python prepare_data.py` writes the two files below; train.py reads them. Override the
root with FINEWEB_DATA_ROOT if you want the token files somewhere other than the repo.
"""
import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FINEWEB_DATA_ROOT", os.path.join(REPO_ROOT, "data"))

TRAIN_FILE = os.path.join(DATA_DIR, "fineweb_train.pt")
VAL_FILE = os.path.join(DATA_DIR, "fineweb_val.pt")
