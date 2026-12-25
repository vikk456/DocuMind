import csv
import re
from pathlib import Path

from rag.embedding import get_vector_store
from rag.loader import load_pdf

EVAL_DIR = Path(__file__).parent
K = 4


def load_questions():
    with open(EVAL_DIR / "questions.csv", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_store(questions):
    chunks = []
    for name in sorted({q["file"] for q in questions}):
        chunks += load_pdf(str(EVAL_DIR / "pdfs" / name), name)
    print(f"Indexed {len(chunks)} chunks\n")
    return get_vector_store(chunks)


def find_position(docs, file, pages):
    for position, doc in enumerate(docs, start=1):
        page = doc.metadata["page"] + 1
        if doc.metadata["source"] == file and page in pages:
            return position
    return None


def main():
    questions = load_questions()
    retriever = build_store(questions).as_retriever(search_kwargs={"k": K})

    positions = []
    for q in questions:
        pages = {int(p) for p in re.findall(r"\d+", q["pages"])}
        docs = retriever.invoke(q["question"])
        position = find_position(docs, q["file"], pages)
        positions.append(position)
        print(f"{position or 'MISS':>4}  {q['question']}")

    total = len(positions)
    hit1 = sum(p == 1 for p in positions)
    hitk = sum(p is not None for p in positions)
    mrr = sum(1 / p for p in positions if p) / total

    print(f"\nHit@1: {hit1}/{total} ({hit1 / total:.0%})")
    print(f"Hit@{K}: {hitk}/{total} ({hitk / total:.0%})")
    print(f"MRR:   {mrr:.2f}")


if __name__ == "__main__":
    main()