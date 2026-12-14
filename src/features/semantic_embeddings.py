"""Frozen sentence-transformer embeddings with complete token-boundary chunking."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
TOKENIZATION_MARGIN = 8


def chunk_text_on_tokens(
    tokenizer: object,
    text: str,
    *,
    max_seq_length: int,
    overlap_tokens: int = 24,
    safety_margin: int = TOKENIZATION_MARGIN,
) -> tuple[list[str], list[int]]:
    """Split text into overlapping decoded token chunks without truncating its tail."""
    if max_seq_length <= 0 or overlap_tokens < 0 or safety_margin < 0:
        raise ValueError("sequence length must be positive and overlap non-negative")
    special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    chunk_size = max_seq_length - special_tokens - safety_margin
    if chunk_size <= 0 or overlap_tokens >= chunk_size:
        raise ValueError("overlap must be smaller than the available model token window")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        prior_truncation = backend.truncation
        backend.no_truncation()
        try:
            token_ids = backend.encode(text, add_special_tokens=False).ids
        finally:
            if prior_truncation is not None:
                backend.enable_truncation(**prior_truncation)
    else:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return [""], [0]
    stride = chunk_size - overlap_tokens
    chunks: list[str] = []
    counts: list[int] = []
    for start in range(0, len(token_ids), stride):
        part = token_ids[start:start + chunk_size]
        chunks.append(
            tokenizer.decode(
                part,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        )
        counts.append(len(part))
        if start + chunk_size >= len(token_ids):
            break
    return chunks, counts


class FrozenSentenceEmbedder:
    """Encode complete posting/profile text using one frozen sentence-transformer."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        *,
        device: str | None = None,
        model: object | None = None,
    ) -> None:
        loaded_from_hub = model is None
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, revision=MODEL_REVISION, device=device)
        self.model = model
        self.model_name = model_name
        self.tokenizer = model.tokenizer
        self.max_seq_length = int(model.max_seq_length)
        get_dimension = getattr(model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = model.get_sentence_embedding_dimension
        self.dimension = int(get_dimension())
        self.revision = (
            getattr(getattr(model, "model", None), "config", None)
            and getattr(model.model.config, "_commit_hash", None)
        ) or getattr(self.tokenizer, "init_kwargs", {}).get("_commit_hash")
        if not self.revision and loaded_from_hub:
            from huggingface_hub import snapshot_download

            self.revision = Path(
                snapshot_download(model_name, revision=MODEL_REVISION, local_files_only=True)
            ).name

    def chunk(self, text: str, *, overlap_tokens: int = 24) -> tuple[list[str], list[int]]:
        return chunk_text_on_tokens(
            self.tokenizer,
            text,
            max_seq_length=self.max_seq_length,
            overlap_tokens=overlap_tokens,
        )

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        overlap_tokens: int = 24,
    ) -> tuple[np.ndarray, dict]:
        started = time.perf_counter()
        all_chunks: list[str] = []
        weights: list[list[int]] = []
        for text in texts:
            chunks, counts = self.chunk(str(text), overlap_tokens=overlap_tokens)
            all_chunks.extend(chunks)
            weights.append(counts)
        chunk_vectors = np.asarray(
            self.model.encode(
                all_chunks,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=False,
            ),
            dtype=float,
        )
        vectors: list[np.ndarray] = []
        offset = 0
        for counts in weights:
            count = len(counts)
            local = chunk_vectors[offset:offset + count]
            offset += count
            token_weights = np.asarray(counts, dtype=float)
            if not token_weights.sum():
                pooled = np.zeros(self.dimension, dtype=float)
            else:
                pooled = np.average(local, axis=0, weights=token_weights)
                norm = np.linalg.norm(pooled)
                if norm:
                    pooled = pooled / norm
            vectors.append(pooled)
        metadata = {
            "model_name": self.model_name,
            "model_revision": self.revision,
            "sentence_transformers_version": _package_version("sentence_transformers"),
            "transformers_version": _package_version("transformers"),
            "max_seq_length": self.max_seq_length,
            "chunk_tokens": (
                self.max_seq_length
                - int(self.tokenizer.num_special_tokens_to_add(pair=False))
                - TOKENIZATION_MARGIN
            ),
            "tokenization_safety_margin": TOKENIZATION_MARGIN,
            "overlap_tokens": overlap_tokens,
            "pooling": "token-count-weighted mean of normalized-free chunk vectors, L2-normalized",
            "embedding_dimension": self.dimension,
            "chunk_count": len(all_chunks),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        return np.vstack(vectors) if vectors else np.empty((0, self.dimension)), metadata

    def encode_records(
        self,
        records: Sequence[Mapping],
        *,
        batch_size: int = 32,
        overlap_tokens: int = 24,
    ) -> tuple[np.ndarray, dict]:
        texts = [
            f"{str(record.get('title') or '').strip()}\n\n"
            f"{str(record.get('description_text') or '').strip()}".strip()
            for record in records
        ]
        return self.encode_texts(texts, batch_size=batch_size, overlap_tokens=overlap_tokens)


def cosine_scores(job_vectors: np.ndarray, candidate_vector: np.ndarray) -> np.ndarray:
    """Return cosine similarities for L2-normalized semantic vectors."""
    jobs = np.asarray(job_vectors, dtype=float)
    candidate = np.asarray(candidate_vector, dtype=float).reshape(-1)
    if jobs.ndim != 2 or jobs.shape[1] != candidate.shape[0]:
        raise ValueError("job and candidate embeddings must have matching dimensions")
    if not np.isfinite(jobs).all() or not np.isfinite(candidate).all():
        raise ValueError("embeddings must contain only finite values")
    job_norms = np.linalg.norm(jobs, axis=1)
    candidate_norm = np.linalg.norm(candidate)
    if candidate_norm == 0:
        return np.zeros(len(jobs), dtype=float)
    normalized_jobs = np.divide(
        jobs,
        job_norms[:, None],
        out=np.zeros_like(jobs),
        where=job_norms[:, None] != 0,
    )
    return normalized_jobs @ (candidate / candidate_norm)


def build_semantic_features(job_vectors: np.ndarray, candidate_vector: np.ndarray) -> np.ndarray:
    """Build matching features from job, candidate, absolute difference, product, cosine."""
    jobs = np.asarray(job_vectors, dtype=float)
    candidate = np.asarray(candidate_vector, dtype=float).reshape(-1)
    if jobs.ndim != 2 or jobs.shape[1] != candidate.shape[0]:
        raise ValueError("job and candidate embeddings must have matching dimensions")
    repeated = np.broadcast_to(candidate, jobs.shape)
    return np.column_stack(
        (jobs, repeated, np.abs(jobs - repeated), jobs * repeated, cosine_scores(jobs, candidate))
    )


def save_embedding_cache(
    path: str | Path,
    records: Sequence[Mapping],
    vectors: np.ndarray,
    metadata: Mapping,
) -> None:
    """Save local generated embeddings and metadata, never raw posting/profile text."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        job_ids=np.asarray([str(record.get("job_id") or "") for record in records]),
        embeddings=np.asarray(vectors, dtype=float),
    )
    meta_path = target.with_suffix(".json")
    with meta_path.open("w", encoding="utf-8") as stream:
        json.dump(dict(metadata), stream, indent=2, sort_keys=True)
        stream.write("\n")


def _package_version(package: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return None
