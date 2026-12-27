"""Pipeline stage 2: persistent Chroma vector database."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import chromadb
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ingestion import DocumentChunk


class VectorDatabase:
    """Persist TF-IDF vectors and metadata in Chroma."""

    COLLECTION_NAME = "uploaded_document"

    def __init__(
        self,
        database_path: Path,
    ):
        self.database_path = Path(
            database_path
        )

        self.database_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.vectorizer_path = (
            self.database_path
            / "tfidf_vectorizer.joblib"
        )

        self.client = chromadb.PersistentClient(
            path=str(self.database_path)
        )

    def rebuild(
        self,
        chunks: List[DocumentChunk],
    ) -> None:
        """Replace the current collection with the uploaded document."""
        if not chunks:
            raise ValueError(
                "No searchable text chunks were created."
            )

        try:
            self.client.delete_collection(
                self.COLLECTION_NAME
            )
        except Exception:
            pass

        collection = self.client.create_collection(
            name=self.COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine"
            },
        )

        documents = [
            chunk.text
            for chunk in chunks
        ]

        try:
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )

            matrix = vectorizer.fit_transform(
                documents
            )

        except ValueError:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
            )

            matrix = vectorizer.fit_transform(
                documents
            )

        embeddings = (
            matrix
            .toarray()
            .astype(np.float32)
            .tolist()
        )

        collection.add(
            ids=[
                chunk.chunk_id
                for chunk in chunks
            ],
            documents=documents,
            embeddings=embeddings,
            metadatas=[
                {
                    "page": chunk.page
                }
                for chunk in chunks
            ],
        )

        joblib.dump(
            vectorizer,
            self.vectorizer_path,
        )

    def search(
        self,
        query: str,
        top_k: int = 6,
    ) -> List[Dict]:
        """Retrieve the most relevant chunks from Chroma."""
        if not self.vectorizer_path.exists():
            return []

        try:
            collection = self.client.get_collection(
                self.COLLECTION_NAME
            )
        except Exception:
            return []

        vectorizer = joblib.load(
            self.vectorizer_path
        )

        query_vector = vectorizer.transform(
            [query]
        )

        query_embedding = (
            query_vector
            .toarray()
            .astype(np.float32)
            .tolist()
        )

        result = collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        documents = result.get(
            "documents",
            [[]],
        )[0]

        metadatas = result.get(
            "metadatas",
            [[]],
        )[0]

        distances = result.get(
            "distances",
            [[]],
        )[0]

        return [
            {
                "text": document,
                "page": int(
                    metadata.get("page", 0)
                ),
                "distance": distance,
            }
            for document, metadata, distance in zip(
                documents,
                metadatas,
                distances,
            )
        ]


def format_context(
    results: List[Dict],
) -> str:
    """Format retrieved results for Groq."""
    return "\n\n".join(
        f"[Page {item['page']}] {item['text']}"
        for item in results
    )