from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import uuid

def get_vector_store(chunks):
    embedder = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = Chroma.from_documents(
        chunks,
        embedder,
        collection_name=f"documind-{uuid.uuid4().hex}",
        collection_metadata={
            "hnsw:M": 64,
            "hnsw:construction_ef": 1000,
            "hnsw:search_ef": 1000,
        },
    )
    return vector_store