"""
rag.py
Loads the sample viral clips dataset, creates HuggingFace embeddings,
stores them in ChromaDB, and retrieves similar viral examples for any segment.
"""

import os
from typing import List, Tuple

from langchain_core.documents import Document

# Prefer modern LangChain packages, with fallback to langchain_community
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma


DEFAULT_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "viral_clips.txt"
)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_viral_clip_documents(dataset_path: str = DEFAULT_DATASET_PATH) -> List[Document]:
    """Read viral_clips.txt and convert each clip block into a LangChain Document."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Viral clips dataset not found at: {dataset_path}"
        )

    with open(dataset_path, "r", encoding="utf-8") as file:
        raw_text = file.read()

    # Split dataset by the '---' separator so each viral example stays intact
    raw_blocks = raw_text.split("---")
    documents: List[Document] = []

    for idx, block in enumerate(raw_blocks, start=1):
        # Remove comment lines starting with '#'
        lines = [
            line for line in block.strip().splitlines()
            if not line.strip().startswith("#")
        ]
        clean_block = "\n".join(lines).strip()
        if clean_block:
            documents.append(
                Document(
                    page_content=clean_block,
                    metadata={"source": "viral_clips.txt", "clip_example_id": idx},
                )
            )

    if not documents:
        raise ValueError("The viral_clips.txt dataset is empty.")

    return documents


def build_viral_vectorstore(
    dataset_path: str = DEFAULT_DATASET_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> Chroma:
    """Create HuggingFace embeddings and index viral clip examples in ChromaDB."""
    documents = load_viral_clip_documents(dataset_path)

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    # Create an in-memory Chroma vector store for simple, fast RAG retrieval
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="viral_clips_collection",
    )
    return vectorstore


def retrieve_similar_clips(
    vectorstore: Chroma, segment_text: str, k: int = 2
) -> Tuple[str, float]:
    """
    Find the top-k most similar viral clip patterns from ChromaDB.

    Returns:
        (formatted_examples_text, best_distance_score)
        Note: Chroma returns L2 distance where smaller = more similar.
    """
    results = vectorstore.similarity_search_with_score(segment_text, k=k)

    if not results:
        return "No matching reference clips found.", 999.0

    formatted_examples: List[str] = []
    best_distance = float(results[0][1])

    for i, (doc, distance) in enumerate(results, start=1):
        formatted_examples.append(f"Example {i}:\n{doc.page_content}")
        best_distance = min(best_distance, float(distance))

    return "\n\n".join(formatted_examples), best_distance
