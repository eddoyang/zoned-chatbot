import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATABASE_URL = os.environ["DATABASE_URL"]

# Vector size of each embedding model. Vectors from different models can't be compared,
# so each model needs its own database: change EMBED_MODEL and DATABASE_URL together.
EMBED_DIMS = {
    "text-embedding-3-small": 1536,  # OpenAI
    "qwen3-embedding:0.6b": 1024,  # the rest run on this computer, in Ollama
    "embeddinggemma": 768,
}
EMBED_MODEL = os.environ.get("EMBED_MODEL", "qwen3-embedding:0.6b")
if EMBED_MODEL not in EMBED_DIMS:
    raise ValueError(f"EMBED_MODEL must be one of {', '.join(EMBED_DIMS)}")
EMBED_DIM = EMBED_DIMS[EMBED_MODEL]
EMBED_LOCAL = EMBED_MODEL != "text-embedding-3-small"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/v1")

# Where the PDFs ingested from the terminal are: your own, and the evaluation ones
CORPUS_ROOTS = (ROOT / "corpus", ROOT / "corpus_eval")
PARSE_CACHE = ROOT / "data/parsed"
CHART_CACHE = ROOT / "data/charts"
# One folder per collection, named by its id. Ids start again in each database, so
# databases for different search models can't share a place.
UPLOADS = ROOT / ("data/uploads-local" if EMBED_LOCAL else "data/uploads")

CHUNK_TOKENS = 800
CHUNK_OVERLAP = 100

TOP_K = 5
POOL_SIZE = 50  # candidates taken from each of dense and keyword search
EF_SEARCH = 100  # must be >= POOL_SIZE, or HNSW returns fewer rows than asked
RERANK_POOL = 30  # fused candidates handed to the reranker
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
# Each of these is a model in Ollama, or a Claude model if the name starts with claude-
ANSWER_MODEL = os.environ.get("ANSWER_MODEL", "qwen3.5:9b")
# Judges whether each citation supports its claim
CHECK_MODEL = os.environ.get("CHECK_MODEL", "qwen3.5:9b")
# Turns follow-ups into full questions
REWRITE_MODEL = os.environ.get("REWRITE_MODEL", "qwen3.5:9b")
# A vision model in Ollama that describes charts while a PDF is added. Off when empty.
CHART_MODEL = os.environ.get("CHART_MODEL", "qwen3.5:9b")
# Used instead of the first two when someone switches to Claude in the app
CLAUDE_ANSWER_MODEL = "claude-sonnet-5"
CLAUDE_CHECK_MODEL = "claude-haiku-5-5"
EARLIER_QUESTIONS = 5  # how far back a follow-up can refer

# Refuse without asking Claude when even the best chunk scores below this. Kept low
# on purpose: the weakest answerable question in Phase 3 scored 0.36, and refusal
# questions scored higher than that, so this only catches unrelated ones.
MIN_RERANK = 0.1
