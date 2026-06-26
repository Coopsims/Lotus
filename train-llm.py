"""
train-llm.py

End-to-end training entry point for the local GPT language model
(~45-85M parameter scale, configured in config/config.py).

Responsibilities:
  * Load + tokenise the corpus with a pure-PyTorch pipeline (see data.py).
  * Build the pure-PyTorch GPT transformer (see model.py).
  * Run an AdamW training loop with:
      - linear warmup + cosine learning-rate decay,
      - weight decay applied only to matmul (2D) parameters,
      - gradient clipping,
      - mixed-precision training via torch.amp autocast (bf16 on CUDA),
      - gradient accumulation for a larger effective batch size,
      - periodic train/val loss estimation + logging,
      - checkpoint saving and resuming.
  * Sample text from the model for a quick qualitative sanity check.

Each model is saved under its own name (config.MODEL_NAME or --name), so
training a new model NEVER overwrites an existing one. To continue an existing
model pass --resume; to start a fresh model use a new --name.

Usage:
    # Train (or resume) the model named in config.MODEL_NAME on a shard.
    uv run python train-llm.py --data F:/llm-data/train/00.jsonl.zst --resume

    # Start a brand-new model without touching previous checkpoints.
    uv run python train-llm.py --name gpt-experiment-2

    # Quick local smoke test on a tiny built-in corpus (no data on disk).
    uv run python train-llm.py --smoke
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from contextlib import nullcontext

import torch
import tiktoken

from config import config
from config import safety_config
from model import GPT
import data as data_mod

# Safety layer (model-independent). Importing here so training runs are recorded
# in the audit log and the constitution in config/safety_config.py is the single
# source of truth referenced by the trainer.
from safety.audit_logger import AuditLogger


# ---------------------------------------------------------------------------
# A tiny built-in corpus used only for --smoke runs so the whole pipeline can
# be validated end-to-end without any data on disk.
# ---------------------------------------------------------------------------
_SMOKE_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Language models learn to predict the next token from context. "
    "Attention is all you need, and transformers scale with data and compute. "
    "Once upon a time, in a land far away, there lived a curious little model. "
)


def get_device() -> str:
    """Pick the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_amp_context(device: str):
    """Return (autocast_context, dtype_str) for mixed-precision training.

    Uses bf16 autocast on CUDA when supported (no GradScaler needed); falls
    back to a no-op context (fp32) on CPU or when bf16 is unavailable.
    """
    if device == "cuda" and config.AMP_DTYPE == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16), "bfloat16"
    if device == "cuda" and config.AMP_DTYPE == "float16":
        return torch.autocast(device_type="cuda", dtype=torch.float16), "float16"
    return nullcontext(), "float32"


def lr_at(step: int, max_iters: int) -> float:
    """Linear warmup followed by cosine decay to MIN_LEARNING_RATE."""
    if step < config.WARMUP_ITERS:
        return config.LEARNING_RATE * (step + 1) / config.WARMUP_ITERS
    if step >= max_iters:
        return config.MIN_LEARNING_RATE
    decay_ratio = (step - config.WARMUP_ITERS) / max(
        1, (max_iters - config.WARMUP_ITERS)
    )
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.MIN_LEARNING_RATE + coeff * (
        config.LEARNING_RATE - config.MIN_LEARNING_RATE
    )


def configure_optimizer(model: GPT) -> torch.optim.Optimizer:
    """AdamW with weight decay applied only to 2D (matmul) parameters."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": config.WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups, lr=config.LEARNING_RATE, betas=(config.BETA1, config.BETA2)
    )


@torch.no_grad()
def estimate_loss(model: GPT, batchers: dict, amp_ctx) -> dict:
    """Average the loss over a few batches for each split."""
    model.eval()
    out = {}
    for split, batcher in batchers.items():
        losses = torch.zeros(config.EVAL_ITERS)
        for k in range(config.EVAL_ITERS):
            xb, yb = batcher.get_batch()
            with amp_ctx:
                _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def load_data(args):
    """Build the train/val batchers.

    Returns ``(batchers, keepalive)`` -- ``keepalive`` is an open HDF5 file
    handle (or None) that must stay alive for the duration of training when the
    data comes from a memory-mapped .h5 token dataset.
    """
    device = get_device()

    # Large pre-tokenised corpora are stored as an on-disk HDF5 token dataset
    # (see data-cleaning/build-token-dataset.py). Stream windows straight off
    # disk so billions of tokens never have to be loaded into RAM.
    if not args.smoke and data_mod.is_h5_path(args.data):
        f, batchers = data_mod.build_h5_batchers(data_path=args.data, device=device)
        n_tokens = int(f[data_mod.H5_DATASET_NAME].shape[0])
        print(f"Loaded {n_tokens:,} tokens (HDF5, memory-mapped): {args.data}")
        return batchers, f

    if args.smoke:
        # Replicate the tiny corpus so there are enough tokens to train on.
        docs = [_SMOKE_TEXT * 20 for _ in range(200)]
        tokens = data_mod.build_token_stream(iter(docs))
    else:
        tokens = data_mod.load_token_stream(
            data_path=args.data,
            limit_docs=args.limit_docs,
        )

    print(f"Loaded {len(tokens):,} tokens.")
    train_tokens, val_tokens = data_mod.train_val_split(tokens)

    batchers = {
        "train": data_mod.TokenBatcher(train_tokens, device=device),
    }
    if len(val_tokens) > config.CONTEXT_LENGTH + 1:
        batchers["val"] = data_mod.TokenBatcher(val_tokens, device=device)
    return batchers, None


def checkpoint_path(args) -> str:
    """Return the .pt path for this run's model.

    Smoke runs use a dedicated name so a quick test can never clobber a real
    model checkpoint.
    """
    name = "_smoke" if args.smoke else args.name
    return os.path.join(config.CHECKPOINT_DIR, f"{name}.pt")


def train(args) -> None:
    device = get_device()
    torch.manual_seed(1337)
    if device == "cuda":
        torch.cuda.manual_seed(1337)
        # Allow TF32 matmuls for extra throughput on Ampere+ GPUs.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    amp_ctx, amp_name = get_amp_context(device)
    print(f"Using device: {device} | precision: {amp_name}")

    # --- Safety layer -----------------------------------------------------
    # The constitution lives in config/safety_config.py and is the single source
    # of truth for the whole project. Record the start of this training run in
    # the always-on audit log so model training itself is auditable. The audit
    # logger cannot be disabled here -- it is independent of the model.
    audit = AuditLogger()
    n_principles = len(safety_config.CONSTITUTIONAL_PRINCIPLES)
    print(f"Safety: loaded constitution ({n_principles} principles) from safety_config.")
    audit.log_action(
        "training_started",
        actor="trainer",
        details={
            "model_name": "_smoke" if args.smoke else args.name,
            "max_iters": args.max_iters,
            "device": device,
            "constitution_principles": n_principles,
        },
        severity=safety_config.SEVERITY_INFO,
    )

    # --- Data -------------------------------------------------------------
    # `h5_file` (if not None) is an open HDF5 handle that must stay alive for
    # the whole run when training from a memory-mapped .h5 token dataset.
    batchers, h5_file = load_data(args)

    # --- Model ------------------------------------------------------------
    model = GPT().to(device)
    print(f"Model parameters: {model.num_parameters() / 1e6:.2f}M")

    # --- Gradient checkpointing -------------------------------------------
    # Recompute block activations in the backward pass to slash activation
    # memory (needed to fit a 1B model on a 16GB GPU). Enable it before
    # torch.compile so the compiled graph captures the checkpointed forward.
    if getattr(config, "GRADIENT_CHECKPOINTING", False):
        model.set_gradient_checkpointing(True)
        print("Gradient checkpointing: enabled.")

    # Build the optimizer on the *original* model parameters (do this before
    # torch.compile so the param groups reference the real, uncompiled tensors;
    # torch.compile shares the same parameters, so optimizer.step() still works).
    optimizer = configure_optimizer(model)

    # --- torch.compile (10-30% speedup) -----------------------------------
    # Capture the model into an optimised graph (operator fusion, fewer Python
    # launches). Only on CUDA; if compilation is unavailable/fails we fall back
    # to the eager model so training never breaks because of it.
    #
    # `raw_model` always points at the underlying GPT (torch.compile wraps it in
    # an OptimizedModule whose state_dict keys gain a "_orig_mod." prefix). We
    # use `raw_model` for all checkpoint load/save so checkpoints stay readable
    # by generate.py and resumable regardless of whether compile was used.
    raw_model = model
    if getattr(config, "TORCH_COMPILE", False) and device == "cuda" and hasattr(torch, "compile"):
        # torch.compile's default inductor backend needs a working Triton
        # install to generate GPU kernels. Triton has no official Windows
        # wheel, so on machines without it the compile() call succeeds but the
        # FIRST forward pass crashes with `TritonMissing` (the compilation is
        # lazy). Check for Triton up front and skip compilation if it's absent
        # so training falls back to the (working) eager model instead of dying.
        import importlib.util
        if importlib.util.find_spec("triton") is None:
            model = raw_model
            print(
                "torch.compile: Triton not installed (no Windows wheel) -> "
                "running the eager model instead. Set TORCH_COMPILE=False in "
                "config to silence this."
            )
        else:
            try:
                model = torch.compile(model)
                print("torch.compile: model compiled (first step will be slower).")
            except Exception as exc:  # pragma: no cover - depends on local toolchain
                model = raw_model
                print(f"torch.compile unavailable, using eager model: {exc}")

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    best_val = float("inf")
    start_step = 0

    ckpt_path = checkpoint_path(args)
    max_iters = args.max_iters if args.max_iters is not None else config.MAX_ITERS

    # --- Resume / no-overwrite safeguard ----------------------------------
    # If a checkpoint with this name already exists:
    #   * with --resume  -> continue training from where it stopped.
    #   * without --resume (and not smoke) -> refuse, so an existing model is
    #     never silently overwritten. Pick a new --name to train a new model.
    if os.path.exists(ckpt_path):
        if args.resume:
            ckpt = torch.load(ckpt_path, map_location=device)
            raw_model.load_state_dict(ckpt["model"])
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("step", 0)) + 1
            best_val = float(ckpt.get("best_val_loss", ckpt.get("val_loss", float("inf"))))
            print(
                f"Resuming '{args.name}' from {ckpt_path}: step {start_step} "
                f"(best val loss {best_val:.4f})"
            )
        elif not args.smoke:
            raise SystemExit(
                f"Refusing to overwrite existing model checkpoint:\n  {ckpt_path}\n"
                f"Pass --resume to continue training it, or choose a new model "
                f"name with --name (or change config.MODEL_NAME) to train a new one."
            )

    if start_step >= max_iters:
        print(
            f"Checkpoint is already at step {start_step} >= max_iters "
            f"{max_iters}; nothing to train. Increase max_iters to continue."
        )

    def save_checkpoint(step: int, val: float):
        torch.save(
            {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "val_loss": val,
                "best_val_loss": best_val,
                # Persist the architecture so generate.py can rebuild it even
                # if config.py later changes.
                "model_args": {
                    "vocab_size": config.VOCAB_SIZE,
                    "context_length": config.CONTEXT_LENGTH,
                    "n_embed": config.N_EMBED,
                    "n_head": config.N_HEAD,
                    "n_blocks": config.N_BLOCKS,
                    "dropout": config.DROPOUT,
                    # Attention efficiency settings so generate.py rebuilds the
                    # exact same architecture (GQA/MQA, sliding window, linear).
                    "n_kv_head": config.N_KV_HEAD,
                    "attention_type": config.ATTENTION_TYPE,
                    "sliding_window": config.SLIDING_WINDOW,
                },
            },
            ckpt_path,
        )

    grad_accum = max(1, config.GRAD_ACCUM_STEPS)
    t0 = time.time()
    model.train()

    for step in range(start_step, max_iters):
        # Set the learning rate for this step.
        lr = lr_at(step, max_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # --- Periodic evaluation + checkpoint -----------------------------
        if step % config.EVAL_INTERVAL == 0 or step == max_iters - 1:
            losses = estimate_loss(model, batchers, amp_ctx)
            msg = " | ".join(f"{k} loss {v:.4f}" for k, v in losses.items())
            dt = time.time() - t0
            print(f"step {step:6d} | lr {lr:.2e} | {msg} | {dt:.1f}s")

            val = losses.get("val", losses["train"])
            if val < best_val:
                best_val = val

        # Save the latest state on the checkpoint cadence (and the final step)
        # so a future run can resume from exactly here.
        if step % config.CHECKPOINT_INTERVAL == 0 or step == max_iters - 1:
            # Use the most recent val estimate if available this step.
            cur_val = best_val
            save_checkpoint(step, cur_val)
            # Run the external eval harness (LAMBADA, HellaSwag, optional val PPL)
            # after every checkpoint so coherence metrics are tracked over training.
            try:
                import eval_harness
                eval_harness.run_eval(str(ckpt_path), step=step)
            except Exception as _eval_exc:
                print(f"[eval] harness skipped (error: {_eval_exc})")

        # --- Forward/backward with gradient accumulation ------------------
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            xb, yb = batchers["train"].get_batch()
            with amp_ctx:
                _, loss = model(xb, yb)
                # Scale so accumulated grads match a single large batch.
                loss = loss / grad_accum
            loss.backward()
            accum_loss += loss.item()

        if config.GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()

        # --- Lightweight train-loss logging -------------------------------
        if step % config.LOG_INTERVAL == 0:
            dt = time.time() - t0
            print(f"  step {step:6d} | lr {lr:.2e} | train loss {accum_loss:.4f} | {dt:.1f}s")

    print(f"Training finished in {time.time() - t0:.1f}s. Best loss: {best_val:.4f}")
    print(f"Checkpoint saved to: {ckpt_path}")

    # --- Qualitative sample ----------------------------------------------
    sample(model, device, amp_ctx, prompt=args.prompt, max_new_tokens=args.gen_tokens)

    # Release the memory-mapped HDF5 token dataset (if we opened one).
    if h5_file is not None:
        h5_file.close()


@torch.no_grad()
def sample(model: GPT, device: str, amp_ctx, prompt: str = "\n", max_new_tokens: int = 100):
    enc = tiktoken.get_encoding(config.TOKENIZER)
    start_ids = enc.encode(prompt, disallowed_special=()) or [enc.eot_token]
    idx = torch.tensor([start_ids], dtype=torch.long, device=device)
    with amp_ctx:
        out = model.generate(
            idx, max_new_tokens=max_new_tokens, temperature=0.9, top_k=200,
            repetition_penalty=1.3,
        )
    text = enc.decode(out[0].tolist())
    # Make the output safe for limited consoles (e.g. Windows cp1252) so a
    # stray byte in the freshly-initialised model's output can't crash the run.
    console_enc = (sys.stdout.encoding or "utf-8")
    text = text.encode(console_enc, errors="replace").decode(console_enc, errors="replace")
    print("\n----- sample -----")
    print(text)
    print("------------------")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a local GPT language model.")
    p.add_argument("--data", default=config.DATA_PATH,
                   help="Parquet dir/file or jsonl(.zst) file/glob to train on.")
    p.add_argument("--name", default=config.MODEL_NAME,
                   help="Model name; checkpoint is saved as <CHECKPOINT_DIR>/<name>.pt. "
                        "Use a new name to train a fresh model without overwriting.")
    p.add_argument("--smoke", action="store_true",
                   help="Run a tiny end-to-end smoke test on a built-in corpus.")
    p.add_argument("--max-iters", dest="max_iters", type=int, default=None,
                   help="Override config.MAX_ITERS.")
    p.add_argument("--limit-docs", dest="limit_docs", type=int, default=None,
                   help="Only read the first N documents (for quick runs).")
    p.add_argument("--resume", action="store_true",
                   help="Resume from this model's last checkpoint instead of starting over.")
    p.add_argument("--prompt", default="\n",
                   help="Prompt used for the post-training text sample.")
    p.add_argument("--gen-tokens", dest="gen_tokens", type=int, default=100,
                   help="Number of tokens to generate in the sample.")
    return p.parse_args()


def make_args() -> argparse.Namespace:
    """Run configuration when launching directly from ``__main__``.

    Edit the values below and just run this file (Run button / right-click ->
    Run) -- no command-line flags needed.
    """
    return argparse.Namespace(
        # Path to a parquet dir/file or a jsonl(.zst) file/glob to train on.
        data=config.DATA_PATH,
        # Model name -> checkpoints/<name>.pt. Change this to train a brand-new
        # model without overwriting an existing one.
        name=config.MODEL_NAME,
        # Set True for a tiny built-in corpus run (no data on disk needed).
        smoke=False,
        # Override config.MAX_ITERS (None = use the configured value).
        max_iters=None,
        # Only read the first N documents (None = read all). Cap it for quick
        # first runs so you don't tokenise a whole 10GB shard up front.
        limit_docs=None,
        # Set True to resume this model from its last checkpoint instead of
        # step 0. Set False (with a fresh `name`) to start a new model.
        resume=True,
        # Prompt used for the post-training text sample.
        prompt="Once upon a time, in a land far away, there lived a curious little model who",
        # Number of tokens to generate in the sample.
        gen_tokens=100,
    )


if __name__ == "__main__":
    # Use command-line flags when any are passed, otherwise fall back to the
    # in-code defaults in make_args() so the file also works from the Run button.
    train(parse_args() if len(sys.argv) > 1 else make_args())
