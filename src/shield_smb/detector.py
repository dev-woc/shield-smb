"""LFCC-GMM countermeasure, adapted from the ASVspoof 2021 baseline.

The official baseline (``gmm.py``, same URL as :mod:`shield_smb.features`)
trains one ``sklearn.mixture.GaussianMixture(n_components=ncomp,
covariance_type='diag', max_iter=10)`` per class, fitting first on every
10th training frame-set and then running extra EM passes (early-stopped on
``gmm.tol``). A clip's score is ``gmm_bona.score(X) - gmm_spoof.score(X)``,
the difference of mean per-frame log-likelihoods; a failed clip scores
``log(1) = 0``.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

DEFAULT_N_COMPONENTS = 512
DEFAULT_MAX_ITER = 10
DEFAULT_MAX_FRAMES_PER_CLASS = 200_000


@dataclass
class LfccGmmDetector:
    n_components: int = DEFAULT_N_COMPONENTS
    max_iter: int = DEFAULT_MAX_ITER
    max_frames_per_class: int = DEFAULT_MAX_FRAMES_PER_CLASS
    seed: int = 0

    gmm_bonafide_: GaussianMixture | None = field(default=None, init=False, repr=False)
    gmm_spoof_: GaussianMixture | None = field(default=None, init=False, repr=False)
    n_components_bonafide_: int | None = field(default=None, init=False, repr=False)
    n_components_spoof_: int | None = field(default=None, init=False, repr=False)

    def _subsample(self, feats: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if feats.shape[0] <= self.max_frames_per_class:
            return feats
        idx = rng.choice(feats.shape[0], size=self.max_frames_per_class, replace=False)
        return feats[idx]

    def _fit_one(self, feats: np.ndarray, rng: np.random.Generator) -> tuple[GaussianMixture, int]:
        feats = self._subsample(feats, rng)
        n_components = self.n_components
        if feats.shape[0] < n_components:
            n_components = max(1, feats.shape[0])
        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type="diag",
            max_iter=self.max_iter,
            random_state=self.seed,
        )
        gmm.fit(feats)
        return gmm, n_components

    def fit(self, feats_bona: np.ndarray, feats_spoof: np.ndarray) -> LfccGmmDetector:
        rng = np.random.default_rng(self.seed)
        self.gmm_bonafide_, self.n_components_bonafide_ = self._fit_one(feats_bona, rng)
        self.gmm_spoof_, self.n_components_spoof_ = self._fit_one(feats_spoof, rng)
        return self

    def score(self, feats: np.ndarray) -> float:
        if self.gmm_bonafide_ is None or self.gmm_spoof_ is None:
            raise RuntimeError("detector has not been fit")
        feats = np.asarray(feats, dtype=np.float64)
        if feats.size == 0 or not np.isfinite(feats).all():
            return float(np.log(1))
        try:
            bona_ll = self.gmm_bonafide_.score(feats)
            spoof_ll = self.gmm_spoof_.score(feats)
        except Exception:
            return float(np.log(1))
        if not (np.isfinite(bona_ll) and np.isfinite(spoof_ll)):
            return float(np.log(1))
        return float(bona_ll - spoof_ll)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> LfccGmmDetector:
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, LfccGmmDetector):
            raise TypeError(f"{path} does not contain an LfccGmmDetector")
        return obj
