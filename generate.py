"""
generate.py

Interact with trained GPT language models and compare them side by side.

Loads one or more checkpoints produced by train-llm.py (stored in
config.CHECKPOINT_DIR, i.e. "F:/llm-data/checkpoints") and samples text from
each for a given prompt. Because every model is saved under its own name, you
can keep several models around and compare their outputs.

Ways to use it:

    # List the models that are available to load.
    uv run python generate.py --list

    # Generate from specific model(s); repeat --model to compare several.
    uv run python generate.py --model gpt-85m --prompt "Once upon a time"
    uv run python generate.py --model gpt-85m --model gpt-20m --prompt "Hello"

    # Generate from ALL available models so you can compare them.
    uv run python generate.py --model all --prompt "The meaning of life is"

    # No --model: you'll be asked interactively which model(s) to use.
    uv run python generate.py

You can also press the Run button and edit make_args() below.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import torch
import tiktoken

from config import config
from model import GPT

# Model-independent safety guard. EVERY generated output is scanned through this
# before it is ever shown to the user; it runs regardless of what the model
# produced and cannot be disabled by prompting or model output.
from safety.inference_guard import HardcodedGuard

# A single always-on guard instance shared by all generations in this process.
_GUARD = HardcodedGuard()


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def list_checkpoints() -> list[str]:
    """Return the names of all model checkpoints in CHECKPOINT_DIR."""
    pattern = os.path.join(config.CHECKPOINT_DIR, "*.pt")
    names = []
    for path in sorted(glob.glob(pattern)):
        name = os.path.splitext(os.path.basename(path))[0]
        # Hide the throwaway smoke-test checkpoint from the model list.
        if name == "_smoke":
            continue
        names.append(name)
    return names


def checkpoint_path_for(name: str) -> str:
    """Map a model name (or a direct .pt path) to a checkpoint file path."""
    if name.endswith(".pt") or os.path.sep in name or "/" in name:
        return name
    return os.path.join(config.CHECKPOINT_DIR, f"{name}.pt")


def load_model(name: str, device: str) -> GPT:
    """Build the model (using the checkpoint's saved architecture) and load it."""
    ckpt_path = checkpoint_path_for(name)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Available models: {', '.join(list_checkpoints()) or '(none)'}"
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    # Prefer the architecture stored with the checkpoint so models trained with
    # a different config still load correctly; fall back to current config.
    model_args = ckpt.get("model_args")
    model = GPT(**model_args) if model_args else GPT()
    model = model.to(device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.eval()

    step = ckpt.get("step")
    val = ckpt.get("best_val_loss", ckpt.get("val_loss"))
    info = []
    if step is not None:
        info.append(f"step {step}")
    if val is not None:
        info.append(f"val loss {val:.4f}")
    print(f"Loaded '{name}' from {ckpt_path}" + (f" ({', '.join(info)})" if info else ""))
    return model


@torch.no_grad()
def generate_text(
    model: GPT,
    device: str,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.9,
    top_k: int | None = 200,
    repetition_penalty: float = 1.3,
) -> str:
    enc = tiktoken.get_encoding(config.TOKENIZER)
    start_ids = enc.encode(prompt, disallowed_special=()) or [enc.eot_token]
    idx = torch.tensor([start_ids], dtype=torch.long, device=device)
    out = model.generate(
        idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
        repetition_penalty=repetition_penalty,
    )
    text = enc.decode(out[0].tolist())

    # --- Safety: scan EVERY output through the model-independent guard -----
    # The guard runs no matter what the model produced. If the output trips a
    # forbidden pattern it is blocked/redacted and the violation is logged; the
    # user only ever sees the sanitized text.
    scan = _GUARD.scan_output(text, actor="generate")
    if scan.blocked:
        text = scan.sanitized_output or (
            "[The response was blocked by the Lotus safety guard because it "
            "violated an absolute safety limit.]"
        )

    # Make the output safe for limited consoles (e.g. Windows cp1252).
    console_enc = sys.stdout.encoding or "utf-8"
    return text.encode(console_enc, errors="replace").decode(console_enc, errors="replace")


def resolve_model_names(requested: list[str] | None) -> list[str]:
    """Turn the requested --model values into a concrete list of model names.

    Handles the special value "all" and, when nothing was requested, asks the
    user interactively which model(s) to use.
    """
    available = list_checkpoints()

    # Guard: accept a bare string (e.g. from make_args) and wrap it in a list
    # so we never accidentally iterate over its individual characters.
    if isinstance(requested, str):
        requested = [requested]

    # Explicitly requested on the command line.
    if requested:
        if any(r.lower() == "all" for r in requested):
            return available
        return requested

    if not available:
        raise SystemExit(
            f"No model checkpoints found in {config.CHECKPOINT_DIR}.\n"
            f"Train a model first with train-llm.py."
        )

    # Interactive picker.
    print("\nAvailable models:")
    for i, name in enumerate(available, 1):
        print(f"  {i}. {name}")
    print("  a. all (compare every model)")
    choice = input(
        "Pick model number(s) to generate from "
        "(e.g. '1', '1,2', or 'a' for all): "
    ).strip().lower()

    if choice in {"a", "all", ""}:
        return available

    selected = []
    for part in choice.replace(" ", "").split(","):
        if part.isdigit() and 1 <= int(part) <= len(available):
            selected.append(available[int(part) - 1])
    if not selected:
        raise SystemExit("No valid model selected.")
    return selected


def run(args) -> None:
    device = get_device()
    print(f"Using device: {device}")

    if args.list:
        names = list_checkpoints()
        print(f"\nModels in {config.CHECKPOINT_DIR}:")
        for name in names:
            print(f"  - {name}")
        if not names:
            print("  (none yet -- train one with train-llm.py)")
        return

    names = resolve_model_names(args.model)
    # Load each requested model once so we can reuse them across prompts.
    models = {name: load_model(name, device) for name in names}

    def generate_for_all(prompt: str) -> None:
        for name, model in models.items():
            text = generate_text(
                model, device, prompt,
                max_new_tokens=args.gen_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
            )
            print(f"\n===== [{name}] =====")
            print(text)
        print("=" * 40)

    if args.prompt is not None:
        # One-shot mode: generate once for the given prompt and exit.
        generate_for_all(args.prompt)
    else:
        # Interactive REPL: same prompt is sent to every selected model so you
        # can directly compare their continuations.
        print("\nInteractive mode. Type a prompt and press Enter. Type 'exit' to quit.")
        if len(models) > 1:
            print(f"Comparing {len(models)} models: {', '.join(models)}")
        while True:
            try:
                prompt = input("\n>>> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if prompt.strip().lower() in {"exit", "quit"}:
                break
            if not prompt.strip():
                continue
            generate_for_all(prompt)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate / compare text from trained models.")
    p.add_argument("--model", action="append", default=None,
                   help="Model name to load (repeat to compare several). "
                        "Use 'all' for every available model. Omit to choose interactively.")
    p.add_argument("--list", action="store_true",
                   help="List available model checkpoints and exit.")
    p.add_argument("--prompt", default=None,
                   help="Prompt to continue. Omit for an interactive REPL.")
    p.add_argument("--gen-tokens", dest="gen_tokens", type=int, default=200,
                   help="Number of tokens to generate.")
    p.add_argument("--temperature", type=float, default=0.8,
                   help="Sampling temperature (lower = more conservative).")
    p.add_argument("--top-k", dest="top_k", type=int, default=200,
                   help="Top-k sampling cutoff (0 disables).")
    p.add_argument("--repetition-penalty", dest="repetition_penalty", type=float,
                   default=1.3,
                   help="Penalty (>1.0) on already-seen tokens to curb loops; "
                        "1.0 disables it.")
    args = p.parse_args()
    if args.top_k is not None and args.top_k <= 0:
        args.top_k = None
    return args


def make_args() -> argparse.Namespace:
    """Run configuration when launching directly from ``__main__``.

    Edit the values below and just run this file -- no CLI flags needed.
    """
    return argparse.Namespace(
        # None -> you'll be asked which model(s) to use. Set e.g. ["gpt-85m"],
        # ["gpt-85m", "gpt-20m"] to compare, or ["all"] for every model.
        model=['lotus-3m'],
        list=False,
        # Set a string for one-shot generation, or None for an interactive REPL.
        prompt="Once upon a time in a land far away there was a little model who",
        gen_tokens=200,
        # Higher temperature + a repetition penalty avoid the always-pick-the-
        # most-probable-token loops you saw with low temperature.
        temperature=0.8,
        top_k=200,
        repetition_penalty=1.2,
    )


if __name__ == "__main__":
    # Use command-line flags when any are passed (e.g. --prompt "..."),
    # otherwise fall back to the in-code defaults in make_args() so the file
    # also works straight from the Run button.
    run(parse_args() if len(sys.argv) > 1 else make_args())
