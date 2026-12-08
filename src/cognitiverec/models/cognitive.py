"""Models C and D: dual memory, associative attention, RPE-gated plasticity. Owner: Mudit.

Model D is this model with `exploration_beta > 0`; its exploration layer is in `exploration.py`
(owner: Abhinav). The modules follow section 1 of the project plan:

1. Memory: a long-term vector u_LT and a buffer of the last M positive interactions.
2. Attention: a_j->i = softmax_j(v_j . v_i / temperature - lambda * lag_j).
3. Reward: r_hat(u, i) = ((1 - alpha_u) * u_LT + alpha_u * u_ST(i)) . v_i, u_ST(i) = sum a_j->i v_j.
4. Decision: rank by r_hat, plus the UCB bonus for Model D, optionally only within the model's own
   top-N candidates so that exploration stays among films the user is likely to want.
5. Feedback: surprise |r - r_hat| moves alpha_u; then memory and u_LT are updated.

Short-term memory can be time-gated: when a request arrives more than `break_seconds` after the
user's last rating, the short-term weight drops to `alpha_after_break`. The harness passes the
request time through `set_request_time`; it is the clock time when recommendations are served, not
anything about what the user rates next.

PROJECT_REPORT.md describes the experimental rationale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cognitiverec.models.base import Recommender
from cognitiverec.models.exploration import ExposureTracker, ucb_bonus
from cognitiverec.models.latent import rating_to_reward, unit_rows, unit_vector
from cognitiverec.models.svd import EMBEDDINGS, item_vectors


class CognitiveRecommender(Recommender):
    """Brain-inspired recommender. Each `use_*` flag and `attention_mode` supports an ablation.

    `embedding` chooses the factorisation: the mean-centred SVD of baseline B2, or PureSVD.
    `normalize_embeddings` chooses the candidate vectors v_i: unit length, or the raw factors that
    keep popularity in their norm. With raw factors, `norm_damping` in [0, 1] scales each vector to
    length ||v_i||^(1 - norm_damping), so 0 keeps the raw length and 1 is unit length. User-side
    vectors are always built from unit-length item vectors, and attention always uses cosine
    similarity, so these settings only change the reward.
    """

    def __init__(
        self,
        *,
        n_factors: int = 32,
        embedding: str = "centred",
        norm_damping: float = 0.0,
        memory_size: int = 12,
        base_alpha: float = 0.55,
        alpha_after_break: float | None = None,
        break_seconds: float = 1800.0,
        decay_lambda: float = 0.15,
        attention_temperature: float = 1.0,
        attention_mode: str = "associative",
        rpe_lr: float = 0.12,
        rpe_center: float = 0.35,
        rpe_smoothing: float = 0.3,
        alpha_min: float = 0.1,
        alpha_max: float = 0.9,
        lt_rate: float = 0.05,
        positive_threshold: float = 4.0,
        exploration_beta: float = 0.0,
        exploration_top_n: int | None = None,
        normalize_embeddings: bool = True,
        use_short_term: bool = True,
        use_rpe: bool = True,
        seed: int = 42,
    ) -> None:
        if attention_mode not in ("associative", "uniform"):
            raise ValueError(f"Unknown attention_mode: {attention_mode}")
        if embedding not in EMBEDDINGS:
            raise ValueError(f"Unknown embedding: {embedding}")
        if not 0.0 <= norm_damping <= 1.0:
            raise ValueError("norm_damping must lie in [0, 1].")
        if exploration_top_n is not None and exploration_top_n < 1:
            raise ValueError("exploration_top_n must be positive or None.")
        self.n_factors = n_factors
        self.embedding = embedding
        self.norm_damping = norm_damping
        self.memory_size = memory_size
        self.base_alpha = base_alpha
        self.alpha_after_break = alpha_after_break
        self.break_seconds = break_seconds
        self.decay_lambda = decay_lambda
        self.attention_temperature = attention_temperature
        self.attention_mode = attention_mode
        self.rpe_lr = rpe_lr
        self.rpe_center = rpe_center
        self.rpe_smoothing = rpe_smoothing
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.lt_rate = lt_rate
        self.positive_threshold = positive_threshold
        self.exploration_beta = exploration_beta
        self.exploration_top_n = exploration_top_n
        self.normalize_embeddings = normalize_embeddings
        self.use_short_term = use_short_term
        self.use_rpe = use_rpe
        self.seed = seed

    def fit(self, history: pd.DataFrame, n_users: int, n_items: int) -> CognitiveRecommender:
        raw = item_vectors(history, n_users, n_items, self.n_factors, self.embedding, self.seed)
        self._unit = unit_rows(raw)
        if self.normalize_embeddings:
            candidates = self._unit
        else:
            lengths = np.linalg.norm(raw, axis=1, keepdims=True)
            candidates = self._unit * np.power(lengths, 1.0 - self.norm_damping)
        self._set_embeddings(candidates, n_users)

        for user, group in history.groupby("user", sort=False):
            items = group["item"].to_numpy()
            ratings = group["rating"].to_numpy(dtype=np.float64)
            weighted = rating_to_reward(ratings)[:, None] * self._unit[items]
            self.u_lt[user] = unit_vector(weighted.mean(axis=0))
            positives = items[ratings >= self.positive_threshold]
            self.memory[user] = [int(item) for item in positives[-self.memory_size :]]
            self.seen[user] = set(items.tolist())
            self.last_time[user] = float(group["timestamp"].max())

        self.exposure = ExposureTracker(np.bincount(history["item"].to_numpy(), minlength=n_items))
        return self

    def _set_embeddings(self, candidate_vectors: np.ndarray, n_users: int) -> None:
        self._candidates = candidate_vectors
        self.u_lt = np.zeros((n_users, candidate_vectors.shape[1]), dtype=np.float64)
        self.memory: list[list[int]] = [[] for _ in range(n_users)]
        self.alpha = np.full(n_users, self.base_alpha, dtype=np.float64)
        self.seen: dict[int, set[int]] = {}
        self.last_time: dict[int, float] = {}
        self.request_time: dict[int, float] = {}

    def set_request_time(self, user: int, timestamp: float) -> None:
        """Record when `user` is being served, so short-term memory can be time-gated."""
        self.request_time[user] = float(timestamp)

    def _effective_alpha(self, user: int) -> float:
        """Return the short-term weight, lowered when the request comes after a break."""
        if self.alpha_after_break is None or user not in self.request_time:
            return float(self.alpha[user])
        gap = self.request_time[user] - self.last_time.get(user, -np.inf)
        return (
            float(self.alpha_after_break) if gap > self.break_seconds else float(self.alpha[user])
        )

    def _attention(self, similarities: np.ndarray) -> np.ndarray:
        """Return attention weights over memory for each candidate, shape (M, candidates).

        Lag is position in the buffer rather than elapsed seconds, because most MovieLens 100K
        ratings share a timestamp with another rating by the same user.
        """
        size = similarities.shape[0]
        if self.attention_mode == "uniform":
            return np.full_like(similarities, 1.0 / size)
        lags = np.arange(size - 1, -1, -1, dtype=np.float64)[:, None]
        logits = similarities / self.attention_temperature - self.decay_lambda * lags
        logits -= logits.max(axis=0, keepdims=True)
        weights = np.exp(logits)
        return weights / weights.sum(axis=0, keepdims=True)

    def _short_term(
        self, memory: list[int], candidates: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return attention weights and the short-term score u_ST(i) . v_i for each candidate."""
        memory_vectors = self._unit[memory]
        unit_targets = self._unit if candidates is None else self._unit[candidates]
        similarities = memory_vectors @ unit_targets.T
        weights = self._attention(similarities)
        if self.normalize_embeddings:
            reward_similarities = similarities
        else:
            targets = self._candidates if candidates is None else self._candidates[candidates]
            reward_similarities = memory_vectors @ targets.T
        return weights, (weights * reward_similarities).sum(axis=0)

    def _expected_reward(
        self, user: int, memory: list[int], candidates: np.ndarray | None = None
    ) -> np.ndarray:
        """Return r_hat for each candidate. With no usable memory this is long-term only."""
        targets = self._candidates if candidates is None else self._candidates[candidates]
        long_term = targets @ self.u_lt[user]
        if not self.use_short_term or not memory:
            return long_term
        _, short_term = self._short_term(memory, candidates)
        alpha = self._effective_alpha(user)
        return (1.0 - alpha) * long_term + alpha * short_term

    def _bonus(self) -> np.ndarray | float:
        if self.exploration_beta <= 0.0:
            return 0.0
        return ucb_bonus(self.exposure.counts, self.exposure.total, self.exploration_beta)

    def _user_bonus(self, user: int, reward: np.ndarray) -> np.ndarray | float:
        """Return the exploration bonus, restricted to the user's top-N unseen candidates if set."""
        bonus = self._bonus()
        if self.exploration_top_n is None or not isinstance(bonus, np.ndarray):
            return bonus
        ranked = reward.astype(np.float64, copy=True)
        ranked[list(self.seen.get(user, ()))] = -np.inf
        top_n = min(self.exploration_top_n, len(ranked))
        keep = np.argpartition(-ranked, top_n - 1)[:top_n]
        restricted = np.zeros_like(bonus)
        restricted[keep] = bonus[keep]
        return restricted

    def score(self, user: int) -> np.ndarray:
        reward = self._expected_reward(user, self.memory[user])
        return reward + self._user_bonus(user, reward)

    def observe(self, user: int, item: int, rating: float, timestamp: float) -> None:
        """Apply the feedback module: surprise moves alpha, then memory and u_LT update.

        alpha moves part of the way towards its target rather than jumping there, so one surprising
        interaction cannot fully redirect a user's plasticity.
        """
        reward = float(rating_to_reward(rating))
        if self.use_rpe:
            expected = self._expected_reward(user, self.memory[user], np.array([item]))[0]
            surprise = abs(reward - float(np.clip(expected, -1.0, 1.0)))
            target = np.clip(
                self.base_alpha + self.rpe_lr * (surprise - self.rpe_center),
                self.alpha_min,
                self.alpha_max,
            )
            self.alpha[user] = (1.0 - self.rpe_smoothing) * self.alpha[
                user
            ] + self.rpe_smoothing * target

        self.seen.setdefault(user, set()).add(int(item))
        self.last_time[user] = float(timestamp)
        if rating >= self.positive_threshold:
            buffer = self.memory[user]
            buffer.append(int(item))
            del buffer[: -self.memory_size]

        consolidated = (1.0 - self.lt_rate) * self.u_lt[user] + self.lt_rate * reward * self._unit[
            item
        ]
        self.u_lt[user] = unit_vector(consolidated)

    def record_impression(self, items: np.ndarray) -> None:
        self.exposure.record(items)

    def evidence_items(self, user: int) -> np.ndarray:
        return np.asarray(self.memory[user], dtype=np.int64)

    def score_components(self, user: int, item: int) -> dict[str, float]:
        """Decompose the displayed score into its actual additive components."""
        long_term = float(self._candidates[item] @ self.u_lt[user])
        reward = float(self._expected_reward(user, self.memory[user], np.array([item]))[0])
        if self.use_short_term and self.memory[user]:
            long_term *= 1.0 - self._effective_alpha(user)
        bonus = self._user_bonus(user, self._expected_reward(user, self.memory[user]))
        return {
            "long_term": long_term,
            "short_term": reward - long_term,
            "exploration": float(bonus[item]) if isinstance(bonus, np.ndarray) else float(bonus),
        }

    def attributions(self, user: int, item: int) -> np.ndarray:
        """Return attention over memory for `item`; empty when short-term memory is off."""
        memory = self.memory[user]
        if not self.use_short_term or not memory:
            return np.empty(0)
        return self._short_term(memory, np.array([item]))[0][:, 0]

    def score_without(self, user: int, entry: int) -> np.ndarray:
        """Score as if one memory entry were absent; remaining lags are recomputed.

        Only the buffer changes: u_LT is left as it is, so this isolates short-term attention.
        """
        memory = self.memory[user]
        # The bonus stays as it was at the actual decision, so only the memory changes.
        bonus = self._user_bonus(user, self._expected_reward(user, memory))
        return self._expected_reward(user, memory[:entry] + memory[entry + 1 :]) + bonus

    def memory_diagnostics(self, user: int, exclude: np.ndarray) -> dict[str, float] | None:
        """Measure whether memory reaches the ranking. None when the user has no memory."""
        memory = self.memory[user]
        if not memory:
            return None
        keep = np.ones(self._unit.shape[0], dtype=bool)
        keep[exclude] = False
        weights, short_term = self._short_term(memory)
        long_term = self._candidates @ self.u_lt[user]
        return {
            "long_term_spread": float(long_term[keep].std()),
            "short_term_spread": float(short_term[keep].std()),
            "recency_share": float(np.mean(weights[:, keep].argmax(axis=0) == len(memory) - 1)),
        }
