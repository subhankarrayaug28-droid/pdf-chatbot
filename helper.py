import re
from dataclasses import dataclass
from io import BytesIO
from typing import Sequence

import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader

EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_BATCH_SIZE = 64


@dataclass(frozen=True)
class TextChunk:
    text: str
    page_number: int


class PDFVectorStore:
    def __init__(self, chunks: Sequence[TextChunk], index: faiss.Index):
        self.chunks = list(chunks)
        self.index = index

    def search(
        self,
        query: str,
        client: OpenAI,
        top_k: int = 4,
    ) -> list[tuple[TextChunk, float]]:
        if not query.strip():
            raise ValueError("Enter a question to search the document.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[query],
        )
        vector = _normalized_vectors([response.data[0].embedding])
        scores, indexes = self.index.search(
            vector,
            min(top_k, len(self.chunks)),
        )
        return [
            (self.chunks[index], float(score))
            for index, score in zip(indexes[0], scores[0])
            if index >= 0
        ]


def load_pdf(pdf_data: bytes) -> list[str]:
    reader = PdfReader(BytesIO(pdf_data))
    if reader.is_encrypted:
        raise ValueError("This PDF is password-protected and cannot be read.")

    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    if not any(pages):
        raise ValueError(
            "No selectable text was found. Scanned PDFs need OCR before uploading."
        )
    return pages


def get_chunks(
    pages: Sequence[str],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[TextChunk]:
    if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap must be smaller.")

    chunks = []
    for page_number, page_text in enumerate(pages, start=1):
        text = re.sub(r"\s+", " ", page_text).strip()
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + chunk_size // 2, end)
                if boundary > start:
                    end = boundary
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(TextChunk(chunk_text, page_number))
            if end == len(text):
                break
            start = end - chunk_overlap

    if not chunks:
        raise ValueError("No readable text was found in the PDF.")
    return chunks


def get_vector_store(
    chunks: Sequence[TextChunk],
    client: OpenAI,
) -> PDFVectorStore:
    if not chunks:
        raise ValueError("There is no document text to index.")

    embeddings = []
    texts = [chunk.text for chunk in chunks]
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts[start : start + EMBEDDING_BATCH_SIZE],
        )
        embeddings.extend(
            item.embedding
            for item in sorted(response.data, key=lambda item: item.index)
        )

    vectors = _normalized_vectors(embeddings)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return PDFVectorStore(chunks, index)


def _normalized_vectors(embeddings: Sequence[Sequence[float]]) -> np.ndarray:
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or not vectors.shape[0]:
        raise ValueError("The embedding service returned no usable vectors.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("The embedding service returned an empty vector.")
    return vectors / norms
