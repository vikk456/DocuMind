from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(question, docs, k):
    scores = model.predict([(question, doc.page_content) for doc in docs])
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in order[:k]]