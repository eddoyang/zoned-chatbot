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

CHUNK_TOKENS = 800
CHUNK_OVERLAP = 100

TOP_K = 5
POOL_SIZE = 50  # candidates taken from each of dense and keyword search
EF_SEARCH = 100  # must be >= POOL_SIZE, or HNSW returns fewer rows than asked
RERANK_POOL = 30  # fused candidates handed to the reranker
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
ANSWER_MODEL = "claude-sonnet-5"
