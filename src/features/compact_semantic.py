"""Compact, interpretable matching features over a frozen sentence encoder."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import numpy as np

from src.features.candidate_profile import profile_terms
from src.features.keyword_baseline import score_keywords
from src.features.semantic_embeddings import cosine_scores


FEATURE_NAMES = (
    "overall_cosine",
    "title_cosine",
    "max_chunk_cosine",
    "top3_mean_chunk_cosine",
    "full_text_term_overlap",
    "title_term_overlap",
)


def extract_compact_semantic_features(
    records: Sequence[Mapping],
    candidate_vector: np.ndarray,
    profile: Mapping,
    embedder: object,
    *,
    batch_size: int = 32,
    overlap_tokens: int = 24,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return compact features, pooled job vectors, and non-sensitive encoder metadata."""
    if not records:
        raise ValueError("at least one posting is required")
    started = time.perf_counter()
    texts = [
        f"{str(record.get('title') or '').strip()}\n\n"
        f"{str(record.get('description_text') or '').strip()}".strip()
        for record in records
    ]
    titles = [str(record.get("title") or "").strip() for record in records]
    grouped_chunks: list[list[str]] = []
    grouped_counts: list[list[int]] = []
    flat_chunks: list[str] = []
    for text in texts:
        chunks, counts = embedder.chunk(text, overlap_tokens=overlap_tokens)
        grouped_chunks.append(chunks)
        grouped_counts.append(counts)
        flat_chunks.extend(chunks)

    chunk_vectors = np.asarray(
        embedder.model.encode(
            flat_chunks,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        ),
        dtype=float,
    )
    title_vectors, title_metadata = embedder.encode_texts(
        titles, batch_size=batch_size, overlap_tokens=overlap_tokens
    )
    candidate = np.asarray(candidate_vector, dtype=float).reshape(-1)
    if candidate.shape != (embedder.dimension,) or not np.isfinite(candidate).all():
        raise ValueError("candidate embedding must be finite and match encoder dimensions")
    if len(chunk_vectors) != len(flat_chunks) or chunk_vectors.shape[1] != embedder.dimension:
        raise ValueError("chunk encoder returned misaligned or unexpected embeddings")
    if len(title_vectors) != len(records) or not np.isfinite(chunk_vectors).all():
        raise ValueError("title or chunk embeddings are invalid")

    candidate_norm = float(np.linalg.norm(candidate))
    candidate_unit = candidate / candidate_norm if candidate_norm else np.zeros_like(candidate)
    pooled_vectors: list[np.ndarray] = []
    chunk_similarities: list[np.ndarray] = []
    offset = 0
    for counts in grouped_counts:
        count = len(counts)
        local = chunk_vectors[offset:offset + count]
        offset += count
        weights = np.asarray(counts, dtype=float)
        pooled = (
            np.average(local, axis=0, weights=weights)
            if weights.sum()
            else np.zeros(embedder.dimension, dtype=float)
        )
        norm = float(np.linalg.norm(pooled))
        pooled_vectors.append(pooled / norm if norm else np.zeros_like(pooled))
        local_norms = np.linalg.norm(local, axis=1)
        local_unit = np.divide(
            local,
            local_norms[:, None],
            out=np.zeros_like(local),
            where=local_norms[:, None] != 0,
        )
        chunk_similarities.append(local_unit @ candidate_unit)

    pooled_array = np.vstack(pooled_vectors) if pooled_vectors else np.empty((0, embedder.dimension))
    title_cosines = cosine_scores(title_vectors, candidate)
    overall_cosines = cosine_scores(pooled_array, candidate)
    terms = profile_terms(profile)
    feature_rows = []
    for index, record in enumerate(records):
        similarities = chunk_similarities[index]
        top = np.sort(similarities)[-3:]
        full_overlap = score_keywords(
            texts[index],
            skills=terms["skills"],
            career_interests=terms["career_interests"],
        )["score"]
        title_overlap = score_keywords(
            titles[index],
            skills=terms["skills"],
            career_interests=terms["career_interests"],
        )["score"]
        feature_rows.append([
            float(overall_cosines[index]),
            float(title_cosines[index]),
            float(np.max(similarities)) if len(similarities) else 0.0,
            float(np.mean(top)) if len(top) else 0.0,
            float(full_overlap),
            float(title_overlap),
        ])
    features = np.asarray(feature_rows, dtype=float).reshape((-1, len(FEATURE_NAMES)))
    if not np.isfinite(features).all():
        raise ValueError("compact semantic features must be finite")
    metadata = {
        "feature_names": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES),
        "encoder_model": embedder.model_name,
        "encoder_revision": embedder.revision,
        "sentence_transformers_version": title_metadata["sentence_transformers_version"],
        "transformers_version": title_metadata["transformers_version"],
        "embedding_dimension": embedder.dimension,
        "max_seq_length": embedder.max_seq_length,
        "chunk_tokens": title_metadata["chunk_tokens"],
        "tokenization_safety_margin": title_metadata["tokenization_safety_margin"],
        "overlap_tokens": overlap_tokens,
        "pooling": "token-count-weighted mean of normalized-free chunk vectors, L2-normalized",
        "chunk_count": len(flat_chunks),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    return features, pooled_array, metadata
