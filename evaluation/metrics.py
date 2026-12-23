"""Ranking metrics. All work on one snapshot (one device) at a time."""
import numpy as np
from scipy.stats import kendalltau


def dcg(rels):
    rels = np.asarray(rels, dtype=float)
    return float(np.sum((2 ** rels - 1) / np.log2(np.arange(2, len(rels) + 2))))


def ndcg_at_k(pred, rel, k=3):
    """pred: predicted scores, rel: graded relevance (ground truth)."""
    pred, rel = np.asarray(pred, float), np.asarray(rel, float)
    order = np.argsort(-pred, kind="stable")
    ideal = dcg(np.sort(rel)[::-1][:k])
    return dcg(rel[order][:k]) / ideal if ideal > 0 else np.nan


def kendall_tau(pred, truth):
    if len(pred) < 2 or np.ptp(truth) == 0 or np.ptp(pred) == 0:
        return np.nan
    return float(kendalltau(pred, truth)[0])


def precision_at_k(pred, truth, k=3):
    """overlap between the top-k predicted and the top-k true items."""
    n = len(pred)
    k = min(k, n)
    top_p = set(np.argsort(-np.asarray(pred), kind="stable")[:k])
    top_t = set(np.argsort(-np.asarray(truth), kind="stable")[:k])
    return len(top_p & top_t) / k


def top1_hit(pred, rel):
    """1 if the item ranked first has the highest ground-truth relevance."""
    rel = np.asarray(rel)
    return float(rel[int(np.argmax(pred))] == rel.max())
