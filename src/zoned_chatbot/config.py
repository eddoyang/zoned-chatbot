import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATABASE_URL = os.environ["DATABASE_URL"]
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
CORPUS_ROOT = ROOT / "corpus"
PARSE_CACHE = ROOT / "data/parsed"
UPLOADS = ROOT / "data/uploads"  # one folder per collection, named by its id

CHUNK_TOKENS = 800
CHUNK_OVERLAP = 100

TOP_K = 5
POOL_SIZE = 50  # candidates taken from each of dense and keyword search
EF_SEARCH = 100  # must be >= POOL_SIZE, or HNSW returns fewer rows than asked
RERANK_POOL = 30  # fused candidates handed to the reranker
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
ANSWER_MODEL = "claude-sonnet-5"
CHECK_MODEL = "claude-haiku-5-5"  # judges whether each citation supports its claim
REWRITE_MODEL = "claude-haiku-5-5"  # turns follow-ups into full questions
EARLIER_QUESTIONS = 5  # how far back a follow-up can refer

# Refuse without asking Claude when even the best chunk scores below this. Kept low
# on purpose: the weakest answerable question in Phase 3 scored 0.36, and refusal
# questions scored higher than that, so this only catches unrelated ones.
MIN_RERANK = 0.1
