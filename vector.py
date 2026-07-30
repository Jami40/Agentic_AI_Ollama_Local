from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


DATA_FILE = Path("realistic_restaurant_reviews.csv")
CACHE_FILE = Path("db") / "restaurant_reviews_cache.pkl"
TOP_K = 5


class LocalRetriever:
    def __init__(self, documents, embeddings_matrix, embedding_model, k=TOP_K):
        self.documents = documents
        self.embeddings_matrix = np.asarray(embeddings_matrix, dtype=np.float32)
        self.embedding_model = embedding_model
        self.k = k

        self.document_norms = np.linalg.norm(self.embeddings_matrix, axis=1)
        self.document_norms[self.document_norms == 0] = 1.0

    def invoke(self, question):
        query_vector = np.asarray(
            self.embedding_model.embed_query(question), dtype=np.float32
        )
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            query_norm = 1.0

        scores = self.embeddings_matrix @ query_vector
        scores = scores / (self.document_norms * query_norm)
        top_indices = np.argsort(scores)[::-1][: self.k]
        return [self.documents[index] for index in top_indices]


def build_documents(frame):
    documents = []
    for index, row in frame.iterrows():
        documents.append(
            Document(
                page_content=f"{row['Title']}\n{row['Review']}",
                metadata={
                    "title": row["Title"],
                    "date": row["Date"],
                    "rating": int(row["Rating"]),
                },
                id=str(index),
            )
        )
    return documents


def load_or_build_retriever():
    embedding_model = OllamaEmbeddings(model="mxbai-embed-large")

    if CACHE_FILE.exists():
        with CACHE_FILE.open("rb") as cache_handle:
            payload = pickle.load(cache_handle)
        documents = payload["documents"]
        embeddings_matrix = payload["embeddings_matrix"]
    else:
        frame = pd.read_csv(DATA_FILE)
        documents = build_documents(frame)
        embeddings_matrix = embedding_model.embed_documents(
            [document.page_content for document in documents]
        )

        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_FILE.open("wb") as cache_handle:
            pickle.dump(
                {
                    "documents": documents,
                    "embeddings_matrix": embeddings_matrix,
                },
                cache_handle,
            )

    return LocalRetriever(documents, embeddings_matrix, embedding_model)


retriever = load_or_build_retriever()