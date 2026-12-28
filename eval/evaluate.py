import csv
import re
import sys
from pathlib import Path

from rag.embedding import get_vector_store
from rag.loader import load_pdf
from rag.retriever import HybridRetriever, tokenize
from rag.reranker import rerank

EVAL_DIR = Path(__file__).parent
K = 4


def load_questions():
    with open(EVAL_DIR / "questions.csv", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_retriever(questions, mode):
    chunks = []
    for name in sorted({q["file"] for q in questions}):
        chunks += load_pdf(str(EVAL_DIR / "pdfs" / name), name)
    print(f"Indexed {len(chunks)} chunks\n")
    store = get_vector_store(chunks)
    if mode == "hybrid":
        return HybridRetriever(store, chunks, k=K)
    if mode == "rerank":
        return HybridRetriever(store, chunks, k=20)
    return store.as_retriever(search_kwargs={"k": K})

def clean(text):
    return " ".join(tokenize(text))

def find_position(docs, file, pages, ans):
    for position, doc in enumerate(docs, start=1):
        page = doc.metadata["page"] + 1
        if doc.metadata["source"] == file and page in pages and clean(ans) in clean(doc.page_content):
            return position
    return None


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "vector"
    questions = load_questions()
    retriever = build_retriever(questions, mode)

    positions = []
    for q in questions:
        pages = {int(p) for p in re.findall(r"\d+", q["pages"])}
        docs = retriever.invoke(q["question"])
        if mode == "rerank":
            docs = rerank(q["question"], docs, 4)
        position = find_position(docs, q["file"], pages, q["ans"])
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