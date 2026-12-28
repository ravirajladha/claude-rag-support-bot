"""Compare BM25 and Chroma on the sample docs with the real embedding model.

Run:  python -m scripts.compare_retrievers     (needs requirements-chroma.txt)
"""

import tempfile
from pathlib import Path

from app.chroma_retriever import ChromaRetriever
from app.ingest import load_folder
from app.retriever import BM25Retriever

# (question, file that holds the answer; None = the docs do not answer it)
QUESTIONS = [
    ("Can I get a refund on my annual plan?", "refund-policy.md"),
    ("How much does the Growth plan cost per agent?", "pricing.md"),
    ("Do you integrate with Slack and Jira?", "integrations.md"),
    ("Can I import tickets from Zendesk?", "faq.md"),
    ("I want my money back", "refund-policy.md"),
    ("Is there an iPhone version?", "faq.md"),
    ("How do I bring a colleague on board?", "faq.md"),
    ("Can I try it before paying?", "pricing.md"),
    ("Cheaper price for a charity?", "pricing.md"),
    ("Is my information safe?", "faq.md"),
    ("What time can I reach a human?", "getting-started.txt"),
    ("zebra quantum lasagna", None),
    ("What is the CEO's favourite colour?", None),
    ("Do you sell laptops?", None),
    ("What is the capital of France?", None),
    ("How do I bake bread?", None),
]


def main() -> None:
    chunks = load_folder(Path(__file__).resolve().parent.parent / "docs")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        engines = {"BM25": BM25Retriever(chunks), "Chroma": ChromaRetriever(chunks, folder)}
        right = dict.fromkeys(engines, 0)
        for question, expected in QUESTIONS:
            print(f"\n{question}  (expected: {expected or 'nothing'})")
            for name, engine in engines.items():
                hits = engine.search(question, k=1)
                found = hits[0][0].source if hits else None
                right[name] += found == expected
                score = f" {hits[0][1]:.2f}" if hits else ""
                print(f"  {'ok ' if found == expected else 'BAD'} {name}: {found or 'nothing'}{score}")
    print()
    for name, n in right.items():
        print(f"{name}: {n}/{len(QUESTIONS)} right")


if __name__ == "__main__":
    main()
