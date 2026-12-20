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

With `dislike_weight > 0` a second buffer holds the user's last films rated 2 stars or lower. Each
candidate loses score in proportion to its similarity to the dislikes it most resembles, so one
dislike takes effect on the next list without refitting. It is off by default.

With `detect_shift=True`, surprise decides when the user's taste has changed. A liked film is
surprising when the long-term profile did not rank it highly. Surprise alone cannot separate a new
taste from random noise, so the model also checks whether the surprising films resemble each other.
Until they do, they wait outside both memories, so odd clicks leave the old taste untouched. Once
they do, the new taste gets up to `shift_share` of the places in the list and the old taste keeps
the rest. This replaces the RPE gate, which reacted to the size of a surprise alone. Off by default.

With `link_share > 0` both memories also recall films through learned film-to-film links, the EASE
weights of Steck (2019). Vectors say which films are alike, links say which films go together once
everything else is accounted for. 0 uses vectors only and 1 uses links only. With 1 and no
short-term weight the model ranks exactly like EASE. Off by default.

With `exact_reasons=True` the reasons behind a score are what each liked film really adds to it,
through both memories. Without it, the reasons are the attention weights, which say where the
model looked and not how much that mattered. Off by default. The scores are the same either way.

PROJECT_REPORT.md describes the experimental rationale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cognitiverec.models.base import Recommender
from cognitiverec.models.ease import EASE
from cognitiverec.models.exploration import ExposureTracker, ucb_bonus
from cognitiverec.models.latent import rating_to_reward, unit_rows, unit_vector
from cognitiverec.models.svd import EMBEDDINGS, item_vectors

DISLIKED_RATING = 2.0  # ratings at or below this enter the dislike buffer
DISLIKE_TEMPERATURE = 0.1  # low, so a candidate answers to the dislike it most resembles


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
        dislike_weight: float = 0.0,
        dislike_memory_size: int = 6,
        detect_shift: bool = False,
        shift_window: int = 8,
        shift_expected: float = 0.9,
        shift_threshold: float = 1.5,
        shift_ramp: float = 1.0,
        shift_share: float = 0.5,
        link_share: float = 0.0,
        link_regularization: float = 200.0,
        exact_reasons: bool = False,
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
        if dislike_weight < 0.0 or dislike_memory_size < 1:
            raise ValueError("dislike_weight must be >= 0 and dislike_memory_size positive.")
        if shift_window < 2 or not 0.0 <= shift_expected <= 1.0 or shift_ramp <= 0.0:
            raise ValueError("shift_window must be >= 2, shift_expected in [0, 1], shift_ramp > 0.")
        if not 0.0 < shift_share < 1.0:
            raise ValueError("shift_share must lie strictly between 0 and 1.")
        if not 0.0 <= link_share <= 1.0:
            raise ValueError("link_share must lie in [0, 1].")
        if exact_reasons and detect_shift:
            raise ValueError("exact_reasons does not cover the surprise detector.")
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
        self.dislike_weight = dislike_weight
        self.dislike_memory_size = dislike_memory_size
        self.detect_shift = detect_shift
        self.shift_window = shift_window
        self.shift_expected = shift_expected
        self.shift_threshold = shift_threshold
        self.shift_ramp = shift_ramp
        self.shift_share = shift_share
        self.link_share = link_share
        self.link_regularization = link_regularization
        self.exact_reasons = exact_reasons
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
        if self.link_share > 0.0:
            ease = EASE(self.link_regularization, self.positive_threshold)
            links = ease.fit(history, n_users, n_items).weights
            # One factor for the whole catalogue puts links on the scale of vector similarities.
            spread = (self._unit @ candidates.T).std()
            self._links = links * (spread / max(links.std(), 1e-12))

        for user, group in history.groupby("user", sort=False):
            items = group["item"].to_numpy()
            ratings = group["rating"].to_numpy(dtype=np.float64)
            weighted = rating_to_reward(ratings)[:, None] * self._unit[items]
            profile = weighted.mean(axis=0)
            self.u_lt[user] = unit_vector(profile)
            liked = ratings >= self.positive_threshold
            positives = items[liked]
            self.likes[user] = [int(item) for item in positives]
            length = max(np.linalg.norm(profile), 1e-10)
            self.trace[user] = rating_to_reward(ratings[liked]) / (len(items) * length)
            self.memory[user] = [int(item) for item in positives[-self.memory_size :]]
            disliked = items[ratings <= DISLIKED_RATING]
            self.dislikes[user] = [int(item) for item in disliked[-self.dislike_memory_size :]]
            self.seen[user] = set(items.tolist())
            self.last_time[user] = float(group["timestamp"].max())

        self.exposure = ExposureTracker(np.bincount(history["item"].to_numpy(), minlength=n_items))
        return self

    def _set_embeddings(self, candidate_vectors: np.ndarray, n_users: int) -> None:
        self._candidates = candidate_vectors
        self.u_lt = np.zeros((n_users, candidate_vectors.shape[1]), dtype=np.float64)
        self.memory: list[list[int]] = [[] for _ in range(n_users)]
        self.dislikes: list[list[int]] = [[] for _ in range(n_users)]
        self.likes: list[list[int]] = [[] for _ in range(n_users)]  # every liked film, in order
        self.trace = [np.empty(0) for _ in range(n_users)]  # each liked film's weight in u_lt
        self._links: np.ndarray | None = None
        self.surprising: list[set[int]] = [set() for _ in range(n_users)]
        self.alpha = np.full(n_users, self.base_alpha, dtype=np.float64)
        self.seen: dict[int, set[int]] = {}
        self.last_time: dict[int, float] = {}
        self.request_time: dict[int, float] = {}

    def set_request_time(self, user: int, timestamp: float) -> None:
        """Record when `user` is being served, so short-term memory can be time-gated."""
        self.request_time[user] = float(timestamp)

    def _after_break(self, user: int) -> bool:
        if user not in self.request_time:
            return False
        gap = self.request_time[user] - self.last_time.get(user, -np.inf)
        return gap > self.break_seconds

    def _effective_alpha(self, user: int) -> float:
        """Return the short-term weight, lowered when the request comes after a break."""
        if self.alpha_after_break is None or not self._after_break(user):
            return float(self.alpha[user])
        return float(self.alpha_after_break)

    def shift_confidence(self, user: int, memory: list[int]) -> tuple[float, list[int]]:
        """Return how sure the model is that taste changed, in [0, 1], and the films behind it.

        Each pair of surprising films is scored by how highly one ranks among all films by
        similarity to the other, which averages 0.5 for unrelated films. The z-score of that
        average grows with both the fit and the number of pairs. Genres are never used.
        """
        fresh = [item for item in memory[-self.shift_window :] if item in self.surprising[user]]
        if not self.detect_shift or len(fresh) < 2 or self._after_break(user):
            return 0.0, fresh
        similarities = self._unit[fresh] @ self._unit.T
        ranks = np.stack([(row[:, None] < row[fresh]).mean(axis=0) for row in similarities])
        pairs = (0.5 * (ranks + ranks.T))[np.triu_indices(len(fresh), 1)]
        z = (pairs.mean() - 0.5) * np.sqrt(12 * len(pairs))
        return float(np.clip((z - self.shift_threshold) / self.shift_ramp, 0.0, 1.0)), fresh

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
        recall = self._with_links(reward_similarities, memory, candidates)
        return weights, (weights * recall).sum(axis=0)

    def _with_links(
        self, similarities: np.ndarray, films: list[int], candidates: np.ndarray | None
    ) -> np.ndarray:
        """Mix links into the similarities of `films` to each candidate."""
        if self._links is None:
            return similarities
        links = self._links[films]
        links = links if candidates is None else links[:, candidates]
        return (1.0 - self.link_share) * similarities + self.link_share * links

    def _long_term(self, user: int, candidates: np.ndarray | None = None) -> np.ndarray:
        """Return the long-term score: the average vector, and the average link of liked films."""
        targets = self._candidates if candidates is None else self._candidates[candidates]
        vectors = targets @ self.u_lt[user]
        if self._links is None:
            return vectors
        likes = [film for film in self.likes[user] if film not in self.surprising[user]]
        if not likes:
            return vectors
        links = self._links[likes].mean(axis=0)
        links = links if candidates is None else links[candidates]
        return (1.0 - self.link_share) * vectors + self.link_share * links

    def contributions(self, user: int, candidates: np.ndarray | None = None) -> np.ndarray:
        """Return what each liked film adds to each candidate's reward, shape (likes, candidates).

        Films rated below the positive threshold also shape the long-term vector. Their part is
        not listed, as "because you did not like X" is no reason to watch something.
        """
        likes = self.likes[user]
        targets = self._candidates if candidates is None else self._candidates[candidates]
        similarities = self._unit[likes] @ targets.T
        added = self.trace[user][:, None] * similarities
        if self._links is not None:
            links = self._links[likes] if candidates is None else self._links[likes][:, candidates]
            added = (1.0 - self.link_share) * added + self.link_share * links / max(1, len(likes))
        memory = self.memory[user]
        if not self.use_short_term or not memory:
            return added
        alpha = self._effective_alpha(user)
        added *= 1.0 - alpha
        # The buffer is always the end of the list of likes.
        recent = self._with_links(similarities[-len(memory) :], memory, candidates)
        added[-len(memory) :] += alpha * self._short_term(memory, candidates)[0] * recent
        return added

    def _expected_reward(
        self, user: int, memory: list[int], candidates: np.ndarray | None = None
    ) -> np.ndarray:
        """Return r_hat for each candidate. With no usable memory this is long-term only."""
        memory = [item for item in memory if item not in self.surprising[user]]
        long_term = self._long_term(user, candidates)
        if not self.use_short_term or not memory:
            return long_term
        _, short_term = self._short_term(memory, candidates)
        alpha = self._effective_alpha(user)
        return (1.0 - alpha) * long_term + alpha * short_term

    def _share_list(self, user: int, memory: list[int], usual: np.ndarray) -> np.ndarray:
        """Give a suspected new taste its share of the places, best films of each taste first.

        Places are shared rather than scores because the two tastes' scores are not comparable.
        Films keep the usual score of the place they land on, so the result stays in score units.
        """
        confidence, fresh = self.shift_confidence(user, memory)
        if confidence == 0.0:
            return usual
        share = confidence * self.shift_share
        unseen = np.ones(len(usual), dtype=bool)
        unseen[list(self.seen.get(user, ()))] = False
        films = np.flatnonzero(unseen)
        new = self._short_term(fresh)[1] - self._avoidance(user)

        def places(scores: np.ndarray) -> np.ndarray:
            rank = np.empty(len(films))
            rank[np.argsort(-scores[films], kind="stable")] = np.arange(1, len(films) + 1)
            return rank

        order = np.argsort(
            np.minimum(places(usual) / (1.0 - share), places(new) / share), kind="stable"
        )
        shared = usual.copy()
        shared[films[order]] = np.sort(usual[films])[::-1]
        return shared

    def _reward(self, user: int, memory: list[int]) -> np.ndarray:
        """Return everything but the exploration bonus, for every film."""
        usual = self._expected_reward(user, memory) - self._avoidance(user)
        return self._share_list(user, memory, usual)

    def _avoidance(self, user: int) -> np.ndarray | float:
        """Return the penalty for resembling the user's recent dislikes.

        The penalty is dislike_weight * max(0, sum_d a_d cos(d, i)) * ||c_i||. Scaling by the
        candidate's length keeps it in the same units as the reward.
        """
        disliked = self.dislikes[user]
        if self.dislike_weight <= 0.0 or not disliked:
            return 0.0
        similarities = self._unit[disliked] @ self._unit.T
        logits = similarities / DISLIKE_TEMPERATURE
        weights = np.exp(logits - logits.max(axis=0, keepdims=True))
        weights /= weights.sum(axis=0, keepdims=True)
        closeness = np.maximum((weights * similarities).sum(axis=0), 0.0)
        return self.dislike_weight * closeness * np.linalg.norm(self._candidates, axis=1)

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
        reward = self._reward(user, self.memory[user])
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

        if timestamp - self.last_time.get(user, -np.inf) > self.break_seconds:
            self.surprising[user] = set()  # a new sitting starts with no suspected change
        if rating >= self.positive_threshold:
            expected = self._unit @ self.u_lt[user]
            if self.detect_shift and (expected < expected[item]).mean() < self.shift_expected:
                self.surprising[user] = self.surprising[user] | {int(item)}

        self.seen.setdefault(user, set()).add(int(item))
        self.last_time[user] = float(timestamp)
        if rating >= self.positive_threshold:
            self.likes[user] = [*self.likes[user], int(item)]
            buffer = self.memory[user]
            buffer.append(int(item))
            del buffer[: -self.memory_size]
        elif rating <= DISLIKED_RATING:
            buffer = self.dislikes[user]
            buffer.append(int(item))
            del buffer[: -self.dislike_memory_size]

        rate = self.lt_rate
        if int(item) in self.surprising[user]:
            rate *= self.shift_confidence(user, self.memory[user])[0]
        consolidated = (1.0 - rate) * self.u_lt[user] + rate * reward * self._unit[item]
        self.u_lt[user] = unit_vector(consolidated)
        trace = (1.0 - rate) * self.trace[user]
        if rating >= self.positive_threshold:
            trace = np.append(trace, rate * reward)
        self.trace[user] = trace / max(np.linalg.norm(consolidated), 1e-10)

    def record_impression(self, items: np.ndarray) -> None:
        self.exposure.record(items)

    def evidence_items(self, user: int) -> np.ndarray:
        films = self.likes[user] if self.exact_reasons else self.memory[user]
        return np.asarray(films, dtype=np.int64)

    def score_components(self, user: int, item: int) -> dict[str, float]:
        """Decompose the displayed score into its actual additive components."""
        memory = self.memory[user]
        long_term = float(self._long_term(user, np.array([item]))[0])
        expected = float(self._expected_reward(user, memory, np.array([item]))[0])
        if self.use_short_term and any(entry not in self.surprising[user] for entry in memory):
            long_term *= 1.0 - self._effective_alpha(user)
        avoidance = self._avoidance(user)
        penalty = float(avoidance[item]) if isinstance(avoidance, np.ndarray) else 0.0
        reward = self._reward(user, memory)
        bonus = self._user_bonus(user, reward)
        return {
            "long_term": long_term,
            "short_term": expected - long_term,
            "avoidance": -penalty,
            "new_taste": float(reward[item]) - (expected - penalty),
            "exploration": float(bonus[item]) if isinstance(bonus, np.ndarray) else float(bonus),
        }

    def attributions(self, user: int, item: int) -> np.ndarray:
        """Return attention over memory for `item`; empty when short-term memory is off.

        Films held back as surprising get no weight until the model suspects a change. With
        `exact_reasons`, return what each liked film adds to the score instead.
        """
        if self.exact_reasons:
            return self.contributions(user, np.array([item]))[:, 0]
        memory = self.memory[user]
        if not self.use_short_term or not memory:
            return np.empty(0)
        target = np.array([item])
        confidence, fresh = self.shift_confidence(user, memory)
        share = confidence * self.shift_share
        held = np.array([entry in self.surprising[user] for entry in memory])
        weights = np.zeros(len(memory))
        if not held.all():
            settled = [entry for entry in memory if entry not in self.surprising[user]]
            weights[~held] = (1.0 - share) * self._short_term(settled, target)[0][:, 0]
        if share > 0.0:
            recent = held & (np.arange(len(memory)) >= len(memory) - self.shift_window)
            weights[recent] = share * self._short_term(fresh, target)[0][:, 0]
        return weights / weights.sum() if weights.sum() > 0.0 else weights

    def score_without(self, user: int, entry: int) -> np.ndarray:
        """Score as if one memory entry were absent; remaining lags are recomputed.

        Only the buffer changes: u_LT is left as it is, so this isolates short-term attention. With
        `exact_reasons` the film leaves both memories, as if it had never been rated.
        """
        memory = self.memory[user]
        # The bonus stays as it was at the actual decision, so only the memory changes.
        bonus = self._user_bonus(user, self._reward(user, memory))
        if self.exact_reasons:
            return self._reward_after_forgetting(user, entry) + bonus
        return self._reward(user, memory[:entry] + memory[entry + 1 :]) + bonus

    def _reward_after_forgetting(self, user: int, entry: int) -> np.ndarray:
        """Return the reward with the user's `entry`-th liked film gone from both memories."""
        likes, trace, profile = self.likes[user], self.trace[user], self.u_lt[user].copy()
        memory = self.memory[user]
        position = entry - (len(likes) - len(memory))
        try:
            self.u_lt[user] = unit_vector(profile - trace[entry] * self._unit[likes[entry]])
            self.likes[user] = likes[:entry] + likes[entry + 1 :]
            kept = memory if position < 0 else memory[:position] + memory[position + 1 :]
            return self._reward(user, kept)
        finally:
            self.likes[user], self.u_lt[user] = likes, profile

    def memory_diagnostics(self, user: int, exclude: np.ndarray) -> dict[str, float] | None:
        """Measure whether memory reaches the ranking. None when the user has no memory."""
        memory = self.memory[user]
        if not memory:
            return None
        keep = np.ones(self._unit.shape[0], dtype=bool)
        keep[exclude] = False
        weights, short_term = self._short_term(memory)
        long_term = self._long_term(user)
        if self.exact_reasons:
            weights = self.contributions(user)
        return {
            "long_term_spread": float(long_term[keep].std()),
            "short_term_spread": float(short_term[keep].std()),
            "recency_share": float(np.mean(weights[:, keep].argmax(axis=0) == len(weights) - 1)),
        }
