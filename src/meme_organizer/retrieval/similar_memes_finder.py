"""kNN 'Similar Memes' finder over separate visual and audio embedding channels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from meme_organizer.data.embedding_store import DEFAULT_EMBEDDINGS_DB, EmbeddingStore

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class SimilarMemeMatch:
    """Single kNN neighbor with per-channel similarity breakdown."""

    file_hash: str
    score: float
    visual_sim: float | None
    audio_sim: float | None
    matched_by: str


class SimilarMemesFinder:
    """Finds top-K similar memes using normalized max(visual, audio) scores."""

    def __init__(
        self,
        db_path: Path = DEFAULT_EMBEDDINGS_DB,
        visual_threshold: float = 0.80,
        audio_threshold: float = 0.97,
    ) -> None:
        self._store = EmbeddingStore(db_path=db_path)
        self._visual_thr = visual_threshold
        self._audio_thr = audio_threshold

    def find_similar(
        self,
        query_hash: str,
        candidate_hashes: list[str],
        top_k: int = 5,
    ) -> list[SimilarMemeMatch]:
        """Return top-K similar memes above calibrated visual or audio thresholds."""
        vis_scores = self._channel_similarities(query_hash, candidate_hashes, "visual", "dinov2-small")
        aud_scores = self._channel_similarities(query_hash, candidate_hashes, "audio", "ast-audioset")

        matches: list[SimilarMemeMatch] = []
        for h in candidate_hashes:
            if h == query_hash:
                continue
            v_sim = vis_scores.get(h)
            a_sim = aud_scores.get(h)
            v_norm = self._normalize(v_sim, self._visual_thr)
            a_norm = self._normalize(a_sim, self._audio_thr)

            if v_norm <= 0.0 and a_norm <= 0.0:
                continue

            if v_norm > 0.0 and a_norm > 0.0:
                matched_by = "visual+audio"
                score = min(1.0, max(v_norm, a_norm) + 0.05)
            elif v_norm > 0.0:
                matched_by = "visual"
                score = v_norm
            else:
                matched_by = "audio"
                score = a_norm

            matches.append(
                SimilarMemeMatch(
                    file_hash=h,
                    score=round(score, 4),
                    visual_sim=round(v_sim, 4) if v_sim is not None else None,
                    audio_sim=round(a_sim, 4) if a_sim is not None else None,
                    matched_by=matched_by,
                )
            )

        matches.sort(key=lambda m: -m.score)
        return matches[:top_k]

    def _channel_similarities(
        self,
        query_hash: str,
        candidate_hashes: list[str],
        modality: str,
        model_id: str,
    ) -> dict[str, float]:
        all_hashes = [query_hash, *[h for h in candidate_hashes if h != query_hash]]
        found, matrix = self._store.get_matrix(all_hashes, modality, model_id)
        if not found or found[0] != query_hash or len(found) < 2:
            return {}
        q_vec = matrix[0]
        sims = matrix[1:] @ q_vec
        return {h: float(s) for h, s in zip(found[1:], sims, strict=True)}

    @staticmethod
    def _normalize(sim: float | None, threshold: float) -> float:
        if sim is None or sim < threshold or threshold >= 1.0:
            return 0.0
        return (sim - threshold) / (1.0 - threshold)
