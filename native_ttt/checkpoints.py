"""Load base EMA weights, training snapshots or standalone Q-TTT weights."""

import re
from pathlib import Path

import torch

from .config import RECIPES
from .model import WorldModel


def convert_keys(weights):
    """Normalize the two historical writer naming schemes."""
    mapped = {}
    for name, tensor in weights.items():
        name = re.sub(r"^mems\.(\d+)\.q\.", r"blocks.\1.memory.", name)
        name = name.replace(".ttt_attn.t.q.", ".memory.target.")
        name = name.replace(".ttt_attn.lr.", ".memory.eta.")
        mapped[name] = tensor
    return mapped


def read_weights(path, recipe):
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(path, framework="pt") as f:
            saved = (f.metadata() or {}).get("recipe")
        if saved and saved != recipe:
            raise ValueError(f"Expected {recipe} but found {saved}")

        return load_file(path)
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    run = ck.get("args", {}).get("run")
    saved = ck.get("recipe") or next((k for k, v in RECIPES.items() if v.run == run), None)
    if saved and saved != recipe:
        raise ValueError(f"Expected {recipe} but found {saved}")
    return convert_keys(ck.get("ema", ck))


def load_model(recipe, path, device="cuda"):
    model = WorldModel(recipe)
    model.load_state_dict(read_weights(path, recipe))
    return model.to(device).eval()


def initialize(model, base):
    missing, extra = model.load_state_dict(read_weights(base, "base"), strict=False)
    expected = {k for k in model.state_dict() if ".memory." in k}
    if set(missing) != expected or extra:
        raise ValueError(f"Expected a base checkpoint. Missing {missing}, unexpected {extra}")


def export():
    import argparse

    from safetensors.torch import save_file

    parser = argparse.ArgumentParser(description="Export just the EMA tensors and recipe name.")
    parser.add_argument("--recipe", choices=RECIPES, required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".safetensors" or args.out.exists():
        parser.error("Specify a new .safetensors file")
    model = load_model(args.recipe, args.ckpt, "cpu")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save_file(model.state_dict(), args.out, metadata={"recipe": args.recipe})


if __name__ == "__main__":
    export()
