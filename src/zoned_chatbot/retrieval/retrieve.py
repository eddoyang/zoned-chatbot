import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from ..config import DATABASE_URL, EF_SEARCH, POOL_SIZE, RERANK_POOL, TOP_K
from ..embed import embed_query

MODES = ("dense", "hybrid", "rerank")

# dense:  nearest by meaning
# sparse: best keyword matches. plainto_tsquery wants every word of the question
#         in one chunk, which almost never happens, so its ANDs become ORs.
# The two rankings are fused with reciprocal rank fusion.
SQL = """
WITH q AS (
    SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS tsq
),
pool AS (
    SELECT c.id, c.embedding <=> %(qvec)s AS distance
    FROM chunks c
    WHERE %(doc_ids)s::bigint[] IS NULL OR c.doc_id = ANY(%(doc_ids)s)
    ORDER BY c.embedding <=> %(qvec)s
    LIMIT %(pool)s
),
dense AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY distance, id) AS rank FROM pool
),
hits AS (
    SELECT c.id, ts_rank(c.tsv, q.tsq) AS score
    FROM chunks c CROSS JOIN q
    WHERE %(use_sparse)s
      AND c.tsv @@ q.tsq
      AND (%(doc_ids)s::bigint[] IS NULL OR c.doc_id = ANY(%(doc_ids)s))
    ORDER BY score DESC, c.id
    LIMIT %(pool)s
),
sparse AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY score DESC, id) AS rank FROM hits
)
SELECT c.id, c.doc_id, c.content, c.context, c.page, d.title, d.filename,
       c.embedding <=> %(qvec)s AS distance,
       dense.rank AS dense_rank, sparse.rank AS sparse_rank,
       COALESCE(1.0 / (60 + dense.rank), 0)
         + COALESCE(1.0 / (60 + sparse.rank), 0) AS rrf,
       -- pages that begin partway through this chunk, as [page, offset]
       ARRAY(
           SELECT ARRAY[p.page, p.char_start - c.char_start]
           FROM pages p
           WHERE p.doc_id = c.doc_id
             AND p.char_start > c.char_start AND p.char_start < c.char_end
           ORDER BY p.char_start
       ) AS page_breaks
FROM dense
FULL JOIN sparse USING (id)
JOIN chunks c USING (id)
JOIN documents d ON d.id = c.doc_id
ORDER BY rrf DESC, c.id
LIMIT %(k)s;
"""


def retrieve(
    question: str,
    k: int = TOP_K,
    doc_ids: list[int] | None = None,
    mode: str = "rerank",
) -> list[dict]:
    """The k best chunks. Lower modes switch steps off, to measure what each adds."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")

    qvec = Vector(embed_query(question))
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(f"SET hnsw.ef_search = {EF_SEARCH}")
            if doc_ids is not None:
                # HNSW filters after searching, so it can miss a chosen document
                # entirely. Scan exactly instead; it's quick at this size.
                cur.execute("SET enable_indexscan = off")
            cur.execute(
                SQL,
                {
                    "q": question,
                    "qvec": qvec,
                    "pool": max(POOL_SIZE, k),
                    "doc_ids": doc_ids,
                    "use_sparse": mode != "dense",
                    "k": max(RERANK_POOL, k) if mode == "rerank" else k,
                },
            )
            hits = cur.fetchall()

    if mode == "rerank" and hits:
        from .rerank import score  # loads torch, so only when needed

        scores = score(question, [f"{h['context']}\n\n{h['content']}" for h in hits])
        for h, s in zip(hits, scores, strict=True):
            h["rerank_score"] = s
        hits.sort(key=lambda h: h["rerank_score"], reverse=True)

    return hits[:k]
