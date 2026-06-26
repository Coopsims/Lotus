import argparse
import re
import unicodedata
from pathlib import Path

import xxhash
from langdetect import detect, LangDetectException
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, StringType, StructField, StructType

# Documents shorter than this are discarded (too little signal to learn from).
MIN_CHARS = 200

# Documents longer than this are discarded (likely garbage / data dumps).
MAX_CHARS = 100_000

# Minimum ratio of alphabetic characters to total characters.
# Filters out documents that are mostly symbols, code noise, or numbers.
MIN_ALPHA_RATIO = 0.70

# Minimum ratio of lines ending with punctuation.
# Filters out itemised dumps, log files, structured data masquerading as text.
MIN_PUNCTUATION_LINE_RATIO = 0.25

# Maximum fraction of lines that are duplicated within a single document.
# Catches boilerplate-heavy pages (cookie notices repeated 50 times, etc.)
MAX_DUPLICATE_LINE_FRACTION = 0.30

# Maximum ratio of words that appear in a predefined stopword set.
# Very low stopword density usually means the text is not natural language.
MIN_STOPWORD_RATIO = 0.10

# Target output shard size in bytes (~128MB per parquet file).
SHARD_SIZE_BYTES = 128 * 1024 * 1024

# Number of Spark partitions to use during processing.
# Rule of thumb: 2-4x your CPU core count.
NUM_PARTITIONS = 16

# Spark local memory allocation.
DRIVER_MEMORY = "24g"
EXECUTOR_MEMORY = "24g"

import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

# # After building spark, before the pipeline
# import nltk
# nltk.download("stopwords", quiet=True)
# from nltk.corpus import stopwords
#
# stopwords_broadcast = spark.sparkContext.broadcast(set(stopwords.words("english")))

def _normalize_text(text: str) -> str:
    """Normalize text for better language detection."""
    if not text:
        return ""
    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse runs of whitespace within lines
    text = re.sub(r"[^\S\n]+", " ", text)
    text = text.strip()
    return text

def _is_english(text: str) -> bool:
    """Detect whether text is English using langdetect."""
    try:
        return detect(text[:2000]) == "en"
    except LangDetectException:
        return False


def _quality_pass(text: str) -> bool:
    """
    Return True if the document passes all quality heuristics.

    Checks (in order of cheapness):
    1. Character length bounds
    2. Alphabetic character ratio
    3. Punctuation-terminated line ratio
    4. Duplicate line fraction
    5. Stopword ratio
    """
    if not text:
        return False

    # --- 1. Length ---
    n_chars = len(text)
    if n_chars < MIN_CHARS or n_chars > MAX_CHARS:
        return False

    # --- 2. Alpha ratio ---
    n_alpha = sum(1 for c in text if c.isalpha())
    if n_alpha / n_chars < MIN_ALPHA_RATIO:
        return False

    # --- 3. Punctuation line ratio ---
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return False
    punct_endings = sum(
        1 for l in lines if l and l[-1] in {".", "!", "?", ":", ";", '"', "'"}
    )
    if punct_endings / len(lines) < MIN_PUNCTUATION_LINE_RATIO:
        return False

    # --- 4. Duplicate line fraction ---
    if len(lines) > 1:
        dup_fraction = 1 - (len(set(lines)) / len(lines))
        if dup_fraction > MAX_DUPLICATE_LINE_FRACTION:
            return False

    # --- 5. Stopword ratio ---
    words = re.findall(r"\b[a-z]+\b", text.lower())
    if words:
        sw_ratio = sum(1 for w in words if w in STOPWORDS) / len(words)
        if sw_ratio < MIN_STOPWORD_RATIO:
            return False

    return True

def _doc_hash(text: str) -> str:
    """
    Compute a fast 64-bit hash of the document for deduplication.
    Uses xxhash for speed (much faster than MD5/SHA on large datasets).
    """
    return xxhash.xxh64(text.encode("utf-8")).hexdigest()

normalize_udf = F.udf(_normalize_text, StringType())
is_english_udf = F.udf(_is_english, BooleanType())
quality_pass_udf = F.udf(_quality_pass, BooleanType())
doc_hash_udf = F.udf(_doc_hash, StringType())

def build_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("PileIngest")
        .master("local[*]")
        .config("spark.driver.memory", DRIVER_MEMORY)
        .config("spark.executor.memory", EXECUTOR_MEMORY)
        # Allow Spark to read .zst compressed JSON natively
        .config("spark.sql.files.ignoreCorruptFiles", "true")
        # Larger shuffle partitions help with the dedup groupBy
        .config("spark.sql.shuffle.partitions", str(NUM_PARTITIONS * 4))
        # Write parquet with snappy compression (fast + reasonable size)
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )

def run_ingest(input_path: str, output_path: str) -> None:
    """Read raw Pile shards, clean/filter/deduplicate, write parquet.

    Pipeline (all in Spark):
      1. Read .jsonl(.zst) shards into a DataFrame.
      2. Normalise the text.
      3. Keep only English documents passing the quality heuristics.
      4. Deduplicate on a content hash.
      5. Write snappy-compressed parquet shards.
    """
    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        df = spark.read.json(input_path)
        if "text" not in df.columns:
            raise ValueError(
                f"Expected a 'text' column, found: {df.columns}"
            )

        df = df.select(F.col("text").cast(StringType()).alias("text"))
        df = df.repartition(NUM_PARTITIONS)

        # 2. Normalise.
        df = df.withColumn("text", normalize_udf(F.col("text")))
        df = df.filter(F.col("text").isNotNull() & (F.length("text") > 0))

        # 3. Quality + language filtering.
        df = df.filter(quality_pass_udf(F.col("text")))
        df = df.filter(is_english_udf(F.col("text")))

        # 4. Deduplicate on a fast content hash.
        df = df.withColumn("doc_hash", doc_hash_udf(F.col("text")))
        df = df.dropDuplicates(["doc_hash"]).drop("doc_hash")

        # 5. Write parquet shards.
        (
            df.write
            .mode("overwrite")
            .option("compression", "snappy")
            .parquet(output_path)
        )
        print(f"Ingest complete. Cleaned corpus written to: {output_path}")
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and deduplicate Pile shards into parquet using Spark."
    )
    parser.add_argument(
        "--input", required=True,
        help="Path/glob to raw .jsonl(.zst) shards (e.g. F:/llm-data/train/*.jsonl.zst).",
    )
    parser.add_argument(
        "--output", required=True,
        help="Output directory for cleaned parquet shards.",
    )
    args = parser.parse_args()
    run_ingest(args.input, args.output)


if __name__ == "__main__":
    main()