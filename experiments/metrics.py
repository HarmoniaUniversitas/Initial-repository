"""
Grid metrics for the HU-PR-01 ARC solver.

This module exists because ``ARC SOLVER`` (now ``experiments/arc_solver.py``)
imported it and it did not exist in the repository, so nothing in the
ARC portion could even be imported. All definitions here are deliberately
small, deterministic, and dependency-free (numpy only).

Definitions
-----------
iou_score(candidate, ground_truth):
    Intersection-over-union over foreground cells (cells != 0).
    Intersection = cells where candidate and truth agree AND truth is
    foreground. Union = cells where either grid is foreground.
    Returns 1.0 when both grids have no foreground cells.

centroid_error(objects_a, objects_b):
    Euclidean distance between the centroids of two object lists, where
    each object is a list of (row, col) cells. Returns 0.0 when both
    lists are empty, and the distance to the origin centroid when one
    list is empty (documented, not hidden).

compute_psi(m, e, H):
    The pre-registered psi operator, psi = sigma(alpha*m - beta*e - gamma*H)
    with alpha = beta = gamma = 1.0. Kept in sync with
    ``HU_PR_01_scaffold.compute_psi``; if the coefficients ever change,
    that requires a new experiment ID and a new pre-registration.
"""

import math

import numpy as np


def iou_score(candidate, ground_truth) -> float:
    """IoU over foreground (non-zero) cells of two grids."""
    cand = np.asarray(candidate)
    truth = np.asarray(ground_truth)
    if cand.shape != truth.shape:
        raise ValueError(
            f"Shape mismatch: candidate {cand.shape} vs ground truth {truth.shape}"
        )
    foreground = truth != 0
    candidate_foreground = cand != 0
    intersection = np.logical_and(foreground, cand == truth).sum()
    union = np.logical_or(foreground, candidate_foreground).sum()
    if union == 0:
        return 1.0
    return float(intersection) / float(union)


def _centroid(cells) -> tuple[float, float]:
    rows = [c[0] for c in cells]
    cols = [c[1] for c in cells]
    return (sum(rows) / len(rows), sum(cols) / len(cols))


def centroid_error(objects_a, objects_b) -> float:
    """Euclidean distance between the centroids of two object lists."""
    cells_a = [cell for obj in objects_a for cell in obj]
    cells_b = [cell for obj in objects_b for cell in obj]
    if not cells_a and not cells_b:
        return 0.0
    if not cells_a or not cells_b:
        present = cells_a or cells_b
        r, c = _centroid(present)
        return float(math.hypot(r, c))
    ra, ca = _centroid(cells_a)
    rb, cb = _centroid(cells_b)
    return float(math.hypot(ra - rb, ca - cb))


def compute_psi(m: float, e: float, H: float) -> float:
    """psi = sigma(m - e - H); pre-registered coefficients alpha=beta=gamma=1.0."""
    logit = m - e - H
    # Numerically stable sigmoid.
    if logit >= 0:
        return float(1.0 / (1.0 + math.exp(-logit)))
    exp_logit = math.exp(logit)
    return float(exp_logit / (1.0 + exp_logit))
