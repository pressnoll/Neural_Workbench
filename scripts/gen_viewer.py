"""Generate checked-in viewer examples from the actual inspection command."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import LlamaConfig

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "web/src/fixtures"


def generate(name, *args):
    proc = subprocess.run(
        [sys.executable, "-m", "neuratrace.cli", "inspect", *args, "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    data = json.loads(proc.stdout)
    expected = "error" if name == "bug_shape" else "ok"
    if data["status"] != expected or not data["root"]:
        raise RuntimeError(data["error"])
    if name == "llama" and data["root"]["param_count"] != 23572403200:
        raise ValueError("Unexpected benchmark configuration")

    def portable(node):
        node.pop("source", None)
        for child in node["children"]:
            portable(child)

    portable(data["root"])
    # Keep repository paths portable and avoid publishing workstation paths.
    for entry in [data["error"], *data["warnings"]]:
        if entry and entry.get("file"):
            entry["file"] = Path(entry["file"]).relative_to(ROOT).as_posix()
    data["loaded_files"] = [
        Path(f).relative_to(ROOT).as_posix() for f in data["loaded_files"]
    ]
    (DEST / (name + ".json")).write_text(
        json.dumps(data, separators=(",", ":")) + "\n", encoding="utf8"
    )
    print(name, data["root"]["param_count"])


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    for name in ["mlp", "mini_gpt", "bug_shape", "bug_broadcast", "cnn_skip"]:
        generate(name, f"tests/fixtures/models/{name}.py:build", "--warn-broadcast")
    generate(
        "grain_net",
        "examples/grain_net.py:build",
        "--input",
        "input:float32[1,3,64,64]",
    )
    with TemporaryDirectory() as directory:
        LlamaConfig(
            architectures=["LlamaForCausalLM"],
            hidden_size=5120,
            num_hidden_layers=40,
            intermediate_size=32768,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=131072,
            tie_word_embeddings=False,
        ).save_pretrained(directory)
        generate("llama", "--hf", directory)
