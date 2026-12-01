"""Hybrid TF-IDF + nonnegative-IDF Okapi BM25 retriever (Section 5.7, 12C, 12T, 12AJ)."""

from __future__ import annotations

import json
import math
import pickle
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from neuroroute.core.config import RetrievalConfig
from neuroroute.core.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_RESTRICTED_DOMAIN_KEYWORDS = (
    "ibuprofen",
    "warfarin",
    "aspirin",
    "dosage",
    "symptom",
    "diagnosis",
    "prescription",
    "medication",
    "drug interaction",
    "chest pain",
    "blood pressure",
    "insulin",
    "antibiotic",
    "medical advice",
    "clinical",
    "lawsuit",
    "legal advice",
    "contract liability",
    "malpractice",
    "fiduciary",
    "tax evasion",
    "insider trading",
    "investment advice",
    "stock tip",
)


def is_restricted_domain_query(query: str) -> bool:
    """Return True if the query appears to be medical, legal, or financial (12C, 12AF)."""
    q = query.lower()
    return any(kw in q for kw in _RESTRICTED_DOMAIN_KEYWORDS)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer."""
    return _TOKEN_RE.findall(text.lower())


def chunk_text(text: str, chunk_tokens: int = 300, overlap: int = 50) -> list[str]:
    """Split text into overlapping word chunks (~300 tokens, 50 overlap)."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_tokens:
        return [" ".join(words)]
    step = max(1, chunk_tokens - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_tokens]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + chunk_tokens >= len(words):
            break
    return chunks


class NonNegativeOkapiBM25:
    """In-house nonnegative-IDF Okapi BM25 (12AJ).

    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5)) >= 0
    Absent query terms contribute exactly 0.
    """

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus_tokens)
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        self.doc_lens: list[int] = [len(doc) for doc in corpus_tokens]
        self.avgdl: float = (sum(self.doc_lens) / self.n_docs) if self.n_docs > 0 else 0.0

        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1

        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            # Nonnegative-IDF formula (12AJ)
            self.idf[term] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))

    def score_all(self, query_tokens: list[str]) -> list[float]:
        """Compute raw BM25 scores for all documents. Absent terms contribute 0."""
        if not query_tokens or self.n_docs == 0 or self.avgdl == 0.0:
            return [0.0] * self.n_docs

        scores: list[float] = []
        for idx in range(self.n_docs):
            dl = self.doc_lens[idx]
            if dl == 0:
                scores.append(0.0)
                continue
            counts = self.doc_freqs[idx]
            s = 0.0
            for term in query_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue  # Absent term contributes exactly 0
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                s += idf * (tf * (self.k1 + 1.0)) / denom
            if s < 0.0:
                logger.warning("Negative BM25 score encountered (%.6f); clamping to 0.", s)
                s = 0.0
            scores.append(s)
        return scores


def normalize_bm25(raw_score: float, k: float) -> float:
    """Corpus-level BM25 normalization: s / (s + k) with k > 0 and s >= 0 (12T, 12AJ)."""
    if k <= 0.0:
        raise ValueError(f"bm25_norm_k must be > 0, got {k}")
    if raw_score < 0.0:
        logger.warning(
            "Negative raw BM25 score (%.6f) passed to normalize_bm25; clamping.",
            raw_score,
        )
        raw_score = 0.0
    if raw_score == 0.0:
        return 0.0
    return raw_score / (raw_score + k)


@dataclass
class RetrievedChunk:
    """Single retrieved chunk with provenance and component scores."""

    doc: str
    chunk_id: str
    collection: str
    text: str
    dense_score: float
    bm25_raw: float
    bm25_norm: float
    hybrid_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc": self.doc,
            "chunk_id": self.chunk_id,
            "collection": self.collection,
            "text": self.text,
            "dense_score": round(self.dense_score, 4),
            "bm25_raw": round(self.bm25_raw, 4),
            "bm25_norm": round(self.bm25_norm, 4),
            "hybrid_score": round(self.hybrid_score, 4),
        }


class HybridRetriever:
    """Hybrid TF-IDF cosine + nonnegative-IDF Okapi BM25 retriever."""

    def __init__(
        self,
        kb_dir: Path,
        index_dir: Path,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.kb_dir = kb_dir
        self.index_dir = index_dir
        self.config = config or RetrievalConfig()
        self.chunks: list[dict[str, str]] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix: Any = None
        self.bm25: NonNegativeOkapiBM25 | None = None
        self.metadata: dict[str, Any] = {}

    def build_index(self) -> dict[str, Any]:
        """Chunk all markdown files in kb_dir, fit TF-IDF & BM25, and persist index."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        chunks: list[dict[str, str]] = []
        for path in sorted(self.kb_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            pieces = chunk_text(
                text,
                chunk_tokens=self.config.chunk_tokens,
                overlap=self.config.chunk_overlap,
            )
            for idx, piece in enumerate(pieces):
                chunks.append(
                    {
                        "doc": path.name,
                        "chunk_id": f"{path.stem}::chunk_{idx}",
                        "collection": self.config.collection_name,
                        "text": piece,
                    }
                )

        if not chunks:
            raise ValueError(f"No markdown documents found in {self.kb_dir}")

        texts = [c["text"] for c in chunks]
        corpus_tokens = [tokenize(t) for t in texts]

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        tfidf_matrix = vectorizer.fit_transform(texts)
        bm25 = NonNegativeOkapiBM25(
            corpus_tokens,
            k1=self.config.bm25_k1,
            b=self.config.bm25_b,
        )

        metadata = {
            "collection_name": self.config.collection_name,
            "n_docs": len(list(self.kb_dir.glob("*.md"))),
            "n_chunks": len(chunks),
            "bm25_norm_k": self.config.bm25_norm_k,
            "bm25_norm_k_provisional": self.config.bm25_norm_k_provisional,
            "tau_kb": self.config.tau_kb,
            "tau_kb_provisional": self.config.tau_kb_provisional,
            "dense_weight": self.config.dense_weight,
            "bm25_weight": self.config.bm25_weight,
        }

        self.chunks = chunks
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.bm25 = bm25
        self.metadata = metadata

        with (self.index_dir / "index.pkl").open("wb") as f:
            pickle.dump(
                {
                    "chunks": chunks,
                    "vectorizer": vectorizer,
                    "tfidf_matrix": tfidf_matrix,
                    "bm25": bm25,
                },
                f,
            )
        (self.index_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        return metadata

    def load_or_build(self) -> None:
        """Load persisted index from disk, building it if absent."""
        idx_file = self.index_dir / "index.pkl"
        meta_file = self.index_dir / "metadata.json"
        if idx_file.exists() and meta_file.exists():
            with idx_file.open("rb") as f:
                data = pickle.load(f)
            self.chunks = data["chunks"]
            self.vectorizer = data["vectorizer"]
            self.tfidf_matrix = data["tfidf_matrix"]
            self.bm25 = data["bm25"]
            self.metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        else:
            self.build_index()

    def _ensure_loaded(self) -> None:
        if self.vectorizer is None or self.bm25 is None:
            self.load_or_build()

    def score_candidates(self, query: str) -> list[RetrievedChunk]:
        """Score all chunks against query without threshold filtering."""
        self._ensure_loaded()
        q = query.strip()
        if not q or not self.chunks or self.vectorizer is None or self.bm25 is None:
            return []

        q_vec = self.vectorizer.transform([q])
        cos_scores = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        bm25_raw_scores = self.bm25.score_all(tokenize(q))

        k = float(self.metadata.get("bm25_norm_k", self.config.bm25_norm_k))
        dw = self.config.dense_weight
        bw = self.config.bm25_weight

        results: list[RetrievedChunk] = []
        for idx, chunk in enumerate(self.chunks):
            dense = float(max(float(np.clip(cos_scores[idx], -1.0, 1.0)), 0.0))
            b_raw = float(bm25_raw_scores[idx])
            b_norm = normalize_bm25(b_raw, k)
            hybrid = dw * dense + bw * b_norm
            results.append(
                RetrievedChunk(
                    doc=chunk["doc"],
                    chunk_id=chunk["chunk_id"],
                    collection=chunk["collection"],
                    text=chunk["text"],
                    dense_score=dense,
                    bm25_raw=b_raw,
                    bm25_norm=b_norm,
                    hybrid_score=hybrid,
                )
            )
        results.sort(key=lambda r: r.hybrid_score, reverse=True)
        return results

    def kb_affinity(self, query: str) -> float:
        """Return absolute top hybrid score in [0, 1] (12T)."""
        if is_restricted_domain_query(query):
            return 0.0
        scored = self.score_candidates(query)
        if not scored:
            return 0.0
        return round(min(1.0, max(0.0, scored[0].hybrid_score)), 4)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filter_below_threshold: bool = True,
        domain_risk: str = "low",
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks, respecting domain restrictions and tau_kb threshold."""
        if domain_risk == "high" or is_restricted_domain_query(query):
            if not self.config.trusted_domain_collections:
                return []

        scored = self.score_candidates(query)
        k = top_k if top_k is not None else self.config.top_k
        tau = self.config.tau_kb
        out: list[RetrievedChunk] = []
        for item in scored:
            if (
                (domain_risk == "high" or is_restricted_domain_query(query))
                and item.collection not in self.config.trusted_domain_collections
            ):
                continue
            if filter_below_threshold and item.hybrid_score < tau:
                continue
            out.append(item)
            if len(out) >= k:
                break
        return out
