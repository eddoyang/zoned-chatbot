import sys
from dataclasses import dataclass

from anthropic import Anthropic

from ..config import ANSWER_MODEL, TOP_K
from ..retrieval.retrieve import retrieve

client = Anthropic()

SYSTEM = (
    "Answer the question using only the provided document excerpts. "
    "Cite the document title and page for each claim. "
    "A marker like [p.12] shows where page 12 begins; cite the page a fact is on. "
    "If the excerpts do not contain the answer, say so plainly. "
    "When excerpts from different documents give different answers, "
    "report both with their sources rather than choosing between them."
)


@dataclass
class Answer:
    text: str
    hits: list[dict]


def mark_pages(hit: dict) -> str:
    """The chunk's text with a [p.N] marker wherever a page begins."""
    text = hit["content"]
    for page, offset in reversed(hit["page_breaks"]):
        text = f"{text[:offset]}[p.{page}] {text[offset:]}"
    return f"[p.{hit['page']}] {text}"


def ask(question: str, hits: list[dict] | None = None) -> Answer:
    if hits is None:
        hits = retrieve(question, k=TOP_K)

    context = "\n\n---\n\n".join(
        f"[{h['title']} | {h['filename']}]\n{mark_pages(h)}" for h in hits
    )

    msg = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=1024,
        system=SYSTEM,
        messages=[
            {
                "role": "user",
                "content": f"<excerpts>\n{context}\n</excerpts>\n\nQuestion: {question}",
            }
        ],
    )

    text = "".join(b.text for b in msg.content if b.type == "text")
    return Answer(text, hits)


def main() -> None:
    answer = ask(" ".join(sys.argv[1:]))
    print(answer.text)


if __name__ == "__main__":
    main()
