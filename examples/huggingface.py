"""Build a small local Hugging Face config without downloading model weights."""

import subprocess
import sys
from tempfile import TemporaryDirectory

from transformers import GPT2Config

with TemporaryDirectory() as directory:
    GPT2Config(
        n_layer=2,
        n_head=4,
        n_embd=64,
        vocab_size=128,
        architectures=["GPT2LMHeadModel"],
    ).save_pretrained(directory)
    subprocess.run(
        [sys.executable, "-m", "neuratrace.cli", "inspect", "--hf", directory],
        check=True,
    )
