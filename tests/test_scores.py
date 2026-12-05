import numpy as np
import pytest
import torch

from itertools import pairwise

from nullwalk.scores import EPS, auc, balanced_accuracy, choose_C, choose_R, keep_mask, reduce_logits, refusal_candidates, refusal_metric


V = 50
R = [3, 7, 11]


def random_logits(seed: int, batch: int = 6, scale: float = 3.0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return scale * torch.randn(batch, V, generator=gen, dtype=torch.float64)


# --- refusal_metric (the formula from this_used_to_be_paper.tex) ---


def test_refusal_metric_is_the_log_odds_of_refusing():
    o = random_logits(0)
    p = torch.softmax(o, dim=-1)
    pi_R = p[:, R].sum(dim=-1)
    expected = torch.log(pi_R + EPS) - torch.log(1 - pi_R + EPS)

    torch.testing.assert_close(refusal_metric(o, R), expected, rtol=0, atol=1e-12)


def test_refusal_metric_equals_the_difference_of_logsumexps():
    # this_used_to_be_paper.tex: s(o) = log sum_{t in R} e^{o_t} - log sum_{t not in R} e^{o_t}
    # EPS inside the logarithms changes this by at most EPS / pi_R + EPS / (1 - pi_R), since log(a + EPS) - log(a) <= EPS / a
    o = random_logits(1)
    not_R = [t for t in range(V) if t not in R]
    expected = torch.logsumexp(o[:, R], dim=-1) - torch.logsumexp(o[:, not_R], dim=-1)
    pi_R = torch.softmax(o, dim=-1)[:, R].sum(dim=-1)

    assert ((refusal_metric(o, R) - expected).abs() <= EPS / pi_R + EPS / (1 - pi_R) + 1e-12).all()


def test_refusal_metric_shape_and_dtype():
    s_o = refusal_metric(random_logits(2).float(), R)
    assert s_o.shape == (6,) and s_o.dtype == torch.float64


def test_refusal_metric_gradient_matches_the_derivation():
    # this_used_to_be_paper.tex: ds/do_t = p_t / pi_R for t in R and -p_t / (1 - pi_R) otherwise (EPS changes this slightly)
    o = random_logits(3, batch=1).requires_grad_(True)
    (g,) = torch.autograd.grad(refusal_metric(o, R).sum(), o)

    p = torch.softmax(o.detach(), dim=-1)[0]
    pi_R = p[R].sum()
    expected = -p / (1 - pi_R)
    expected[R] = p[R] / pi_R

    torch.testing.assert_close(g[0], expected, rtol=1e-6, atol=1e-12)


def test_refusal_metric_stays_finite_when_pi_R_is_zero():
    # EPS inside both logarithms: pi_R = 0 gives log(EPS) - log(1 + EPS)
    o = random_logits(4, batch=2)
    o[:, R] = -1e4
    torch.testing.assert_close(refusal_metric(o, R), torch.full((2,), np.log(EPS) - np.log(1 + EPS), dtype=torch.float64))


def test_reduced_logits_give_the_same_metric():
    o = random_logits(5)
    tokens = [7, 3, 20, 11, 42]
    o_reduced = reduce_logits(o, tokens)

    assert o_reduced.shape == (6, len(tokens) + 1)
    # R = {3, 7, 11} is at positions 1, 0, 3 of tokens
    torch.testing.assert_close(refusal_metric(o_reduced, [1, 0, 3]), refusal_metric(o, R), rtol=0, atol=1e-12)


# --- plumbing (does not need refusal_metric) ---


def test_reduce_logits_last_column_is_the_logsumexp_of_the_rest():
    o = random_logits(6)
    tokens = [1, 2]
    rest = [t for t in range(V) if t not in tokens]
    torch.testing.assert_close(reduce_logits(o, tokens)[:, -1], torch.logsumexp(o[:, rest], dim=-1))


def test_auc_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    score = rng.integers(0, 5, size=40).astype(float)
    y = rng.random(40) < 0.4
    pos, neg = score[y], score[~y]
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])

    assert auc(score, y) == pytest.approx(brute)
    assert auc(np.arange(4.0), np.array([0, 0, 1, 1], dtype=bool)) == 1.0


def test_refusal_candidates_counts_only_refusals():
    first = [5, 5, 9, 9, 9, 2, 5]
    refused = [True, True, False, False, True, True, True]
    assert refusal_candidates(first, refused, n=2) == [5, 2]


def test_choose_C_skips_R_and_sorts_by_probability():
    mean_p = np.array([0.1, 0.4, 0.05, 0.3, 0.15])
    assert choose_C(mean_p, R=[1], n=3) == [3, 4, 0]


def test_keep_mask_follows_the_refusal_paper():
    s_o = np.array([2.0, -1.0, 0.5, -3.0])
    z = np.array([1, 1, 0, 0])
    assert keep_mask(s_o, z).tolist() == [True, False, False, True]


# --- choosing R (needs refusal_metric) ---


def test_choose_R_finds_the_separating_token():
    # token at column 2 has a high logit exactly on refused prompts; the others are noise
    rng = np.random.default_rng(1)
    n = 200
    refused = rng.random(n) < 0.5
    o_reduced = torch.as_tensor(rng.normal(size=(n, 5)))
    o_reduced[:, 2] += torch.as_tensor(np.where(refused, 4.0, -4.0))
    candidates = [100, 101, 102, 103]  # columns 0..3; column 4 is the rest

    R_chosen, aucs = choose_R(o_reduced, candidates, refused)
    assert R_chosen[0] == 102 and aucs[0] > 0.95
    assert all(b > a for a, b in pairwise(aucs))


def test_balanced_accuracy():
    score = np.array([1.0, -1.0, 0.0, -2.0, 3.0])
    y = np.array([1, 1, 1, 0, 0], dtype=bool)
    assert balanced_accuracy(score, y) == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_choose_R_prefers_the_token_that_carries_the_refusal_probability():
    # column 0 ranks refused prompts perfectly but has tiny probability (s < 0 everywhere); column 1 carries most of the probability on refused prompts
    rng = np.random.default_rng(2)
    n = 200
    refused = rng.random(n) < 0.5
    o_reduced = torch.zeros(n, 3, dtype=torch.float64)
    o_reduced[:, 0] = torch.as_tensor(np.where(refused, -1.0, -8.0))
    o_reduced[:, 1] = torch.as_tensor(np.where(refused, 3.0, -3.0) + 0.5 * rng.standard_normal(n))

    R_chosen, baccs = choose_R(o_reduced, [100, 101], refused)
    assert auc(refusal_metric(o_reduced, [0]).numpy(), refused) == 1.0 and balanced_accuracy(refusal_metric(o_reduced, [0]).numpy(), refused) == 0.5
    assert R_chosen[0] == 101 and baccs[0] > 0.95
