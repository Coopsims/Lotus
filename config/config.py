# ---------------------------------------------------------------------------
# Model architecture (GPT-2 small style, scaled config)
# ---------------------------------------------------------------------------
# Vocabulary size. tiktoken "gpt2" emits ids in [0, 50257); we pad up to a
# multiple of 64 (50304) for slightly better tensor-core / matmul efficiency.
VOCAB_SIZE = 50304

# Maximum sequence length (the attention context window).
# Reduced 1024 -> 512 to roughly halve attention/activation memory.
CONTEXT_LENGTH = 512

# Width of the residual stream / token embedding dimension.
# Doubled the model from the previous ~340M (1280/14): that config only used
# ~7.9GB VRAM, leaving plenty of headroom on a 16GB GPU. 1536 width + 21 blocks
# gives ~673M params (~2x) while still fitting comfortably (see budget below).
N_EMBED = 1536

# Number of attention heads. Must divide N_EMBED evenly (1536 / 16 = 96).
N_HEAD = 16

# Number of transformer blocks stacked on top of each other.
# Raised from 14 to 21 to roughly double the parameter count to ~673M.
N_BLOCKS = 21

# Dropout probability applied throughout the model.
DROPOUT = 0.1

# ---------------------------------------------------------------------------
# Attention efficiency options (all implemented from scratch in model.py)
# ---------------------------------------------------------------------------
# Which attention implementation each block uses:
#   "flash"  -> scaled dot-product attention that dispatches to the fused
#               FlashAttention / memory-efficient CUDA kernels (same maths as
#               standard MHA, 2-4x faster, much lower VRAM). Also supports
#               GQA/MQA (via N_KV_HEAD) and sliding-window attention
#               (via SLIDING_WINDOW).
#   "linear" -> linear attention (kernel-feature-map formulation) with O(n)
#               cost instead of O(n^2); an active research direction (cf.
#               Mamba / RWKV). Lower quality than softmax attention but cheap.
ATTENTION_TYPE = "flash"

# Number of KEY/VALUE heads (Grouped-Query Attention).
#   N_KV_HEAD == N_HEAD -> standard Multi-Head Attention (every query head has
#                          its own K/V).
#   N_KV_HEAD == 1      -> Multi-Query Attention (all query heads share one K/V;
#                          drastically reduces the KV cache / memory).
#   1 < N_KV_HEAD < N_HEAD -> Grouped-Query Attention (groups of query heads
#                          share K/V; the Llama-2/3 middle ground).
# Must divide N_HEAD evenly.
N_KV_HEAD = 16  # (== N_HEAD -> standard MHA)

# Sliding-Window Attention size (Mistral-style local attention).
#   0  -> disabled: every token attends to all previous tokens (global causal).
#   >0 -> each token only attends to itself and the previous (window-1) tokens,
#         turning the O(n^2) attention into O(n * window) for long sequences.
SLIDING_WINDOW = 0

# Rough parameter budget for this configuration (weights tied):
#   token embedding : 50304 * 1536                =   77,266,944
#   position embed  : 512   * 1536                =      786,432
#   21 transformer blocks (~12 * 1536^2 each)     =  ~594,000,000
#   -------------------------------------------------------------
#   total                                         ~ 673M parameters (~2x the
#   previous 340M). The trainer prints the exact count at startup.
#
#   MEMORY NOTE: AdamW keeps ~16 bytes per parameter (fp32 weights copy + grad
#   + 2 moment buffers). At ~673M params that is ~10.8GB of optimizer state.
#   Plus the bf16 weights and (gradient-checkpointed) activations, training
#   uses roughly ~13GB -- the previous 340M model used only ~7.9GB, so this 2x
#   model still fits within a 16GB GPU with headroom. With BATCH_SIZE=1,
#   CONTEXT_LENGTH=512, gradient checkpointing and bf16 (all set below) this is
#   safe. If you hit CUDA OOM, lower N_BLOCKS or CONTEXT_LENGTH.

# ---------------------------------------------------------------------------
# Training hyper-parameters
# ---------------------------------------------------------------------------
# Number of independent sequences processed in parallel per forward/backward.
# Keep this within GPU memory; use GRAD_ACCUM_STEPS to grow the *effective*
# batch without using more memory.
# Reduced to 1 micro-sequence per forward/backward to minimise activation
# memory; the large effective batch is recovered via GRAD_ACCUM_STEPS below.
# Raise it (2, 4, ...) only if you confirm spare VRAM.
BATCH_SIZE = 1

# Accumulate gradients over this many micro-batches before each optimizer
# step. Effective batch size = BATCH_SIZE * GRAD_ACCUM_STEPS (= 64 here, same
# as the previous 2 x 32 config, but using far less memory per step).
GRAD_ACCUM_STEPS = 64

# Peak learning rate for the AdamW optimizer.
LEARNING_RATE = 6e-4

# Minimum learning rate reached at the end of cosine decay.
MIN_LEARNING_RATE = 6e-5

# Total number of optimisation steps.
MAX_ITERS = 100000

# Linear warmup steps before cosine decay kicks in.
WARMUP_ITERS = 1000

# How often (in steps) to run the evaluation loop / estimate val loss.
EVAL_INTERVAL = 500

# How often (in steps) to write a checkpoint to disk. At 1B scale runs last a
# long time, so checkpoint every 5k steps to bound lost work after a crash.
CHECKPOINT_INTERVAL = 5000

# How often (in steps) to print a training-loss log line.
LOG_INTERVAL = 10

# Number of batches averaged when estimating train/val loss.
EVAL_ITERS = 100

# AdamW parameters.
WEIGHT_DECAY = 0.1
BETA1 = 0.9
BETA2 = 0.95

# Gradient clipping max-norm (0 disables clipping).
GRAD_CLIP = 1.0

# Fraction of the token stream held out for validation.
VAL_SPLIT = 0.0005

# ---------------------------------------------------------------------------
# Mixed precision
# ---------------------------------------------------------------------------
# Autocast dtype for mixed-precision training on CUDA. "bfloat16" is preferred
# on Ampere+ GPUs (e.g. RTX 50-series) and needs no GradScaler. Falls back to
# fp32 automatically when CUDA / bf16 is unavailable (see train-llm.py).
AMP_DTYPE = "bfloat16"

# ---------------------------------------------------------------------------
# torch.compile
# ---------------------------------------------------------------------------
# Compile the model with torch.compile for a ~10-30% speedup (graph capture +
# kernel fusion). Enabled on CUDA only; falls back gracefully if compilation is
# unavailable (see train-llm.py). The first step is slow while it compiles.
TORCH_COMPILE = True

# ---------------------------------------------------------------------------
# Gradient checkpointing
# ---------------------------------------------------------------------------
# Recompute each transformer block's activations during the backward pass
# instead of storing them. This trades ~20-30% extra compute for a large drop
# in activation memory, which is essentially required to fit a 1B model on a
# 16GB GPU. Enabled on CUDA during training only (see train-llm.py); has no
# effect on inference/generation.
GRADIENT_CHECKPOINTING = True

# ---------------------------------------------------------------------------
# Data / IO
# ---------------------------------------------------------------------------
# Root folder that holds the training data (raw Pile shards live here).
DATA_DIR = "F:/llm-data"

# A parquet dir/file OR a raw .jsonl/.jsonl.zst shard/glob to train on.
# Defaults to the small validation shard, which exists on disk; point it at a
# training shard (e.g. "F:/llm-data/train/00.jsonl.zst") for a real run.
DATA_PATH = "F:/llm-data/tokens.h5"

# Name of the column that holds the raw document text.
TEXT_COLUMN = "text"

# tiktoken encoding name used for tokenisation.
TOKENIZER = "gpt2"

# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
# Where to write model checkpoints. Each model is saved under its own name
# (see MODEL_NAME) so training a new model never overwrites an existing one.
CHECKPOINT_DIR = "F:/llm-data/checkpoints"

# Default name for the model being trained. The checkpoint file is
# "{CHECKPOINT_DIR}/{MODEL_NAME}.pt". Change this (or pass --name) to train a
# brand-new model without clobbering a previous one.
MODEL_NAME = "lotus-3m"


