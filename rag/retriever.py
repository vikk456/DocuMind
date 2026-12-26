import re

from rank_bm25 import BM25Okapi

CANDIDATES = 20
RRF_K = 60


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def chunk_key(doc):
    return (doc.metadata["source"], doc.metadata["page"], doc.page_content)


class HybridRetriever:
    def __init__(self, vector_store, chunks, k=4):
        self.vector_store = vector_store
        self.chunks = chunks
        self.k = k
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])

    def keyword_search(self, question):
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in order[:CANDIDATES] if scores[i] > 0]

    def invoke(self, question):
        vector_docs = self.vector_store.similarity_search(question, k=CANDIDATES)
        keyword_docs = self.keyword_search(question)

        scores = {}
        docs = {}
        for results in (vector_docs, keyword_docs):
            for rank, doc in enumerate(results, start=1):
                key = chunk_key(doc)
                docs[key] = doc
                scores[key] = scores.get(key, 0) + 1 / (RRF_K + rank)

        best = sorted(scores, key=scores.get, reverse=True)
        return [docs[key] for key in best[:self.k]]