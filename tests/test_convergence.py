from itertools import product
from pathlib import Path

import pytest
import torch

from sea_hmm.data import AnchoredIntent
from sea_hmm.experiments.data import observation_model, random_stream
from sea_hmm.selection import convergence

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "cfg"


@pytest.mark.parametrize("case_index", range(7))
def test_streaming_checkpoints_match_hmm_oracles(case_index):
    base, pair = convergence.load_cases(CONFIG_ROOT)
    case = [*base, *pair][case_index]
    intent = case.build()
    prefixes = convergence.sample_prefixes(case, intent, 2)
    suffixes = intent.sample_continuations(prefixes, 8, num_samples=3, generator=random_stream(42, "test"))
    belief = convergence.prefix_belief(intent, prefixes)
    horizons = (1, 2, 4, 8)

    for k, checkpoint in zip(horizons, convergence.checkpoint_posteriors(intent, belief, suffixes, horizons), strict=True):
        full = torch.cat((prefixes[:, None].expand(-1, 3, -1, *prefixes.shape[2:]), suffixes[:, :, :k]), dim=2)
        flat = full.flatten(0, 1)
        if isinstance(intent, AnchoredIntent):
            anchor = case.prefix_length - 1 + convergence.anchor_ahead(intent)
            expected = intent.intent_posterior(flat, anchors=anchor)
            if checkpoint.endpoint_joint is not None:
                last = intent.hmm.filter(flat)[:, -1].unflatten(0, (2, 3))
                torch.testing.assert_close(checkpoint.endpoint_joint.sum(dim=-2), last)
        else:
            expected = intent.intent_posterior(flat)
            assert checkpoint.endpoint_joint is None
        torch.testing.assert_close(checkpoint.intent.flatten(0, 1), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("case_index", (0, 2, 5, 6))
def test_exact_weights_and_monotonicity(case_index):
    base, pair = convergence.load_cases(CONFIG_ROOT)
    case = [*base, *pair][case_index]
    intent = case.build()
    prefixes = convergence.sample_prefixes(case, intent, 2)
    belief = convergence.prefix_belief(intent, prefixes)
    symbols = observation_model(intent).num_symbols
    head = intent.target_probs
    if isinstance(intent, AnchoredIntent):
        prefix_posterior = intent.intent_posterior(
            prefixes, anchors=case.prefix_length - 1 + convergence.anchor_ahead(intent)
        )
    else:
        prefix_posterior = intent.intent_posterior(prefixes)

    previous = torch.zeros((len(prefixes), 1), dtype=belief.dtype)
    for k in (1, 2, 4):
        suffixes = torch.tensor(list(product(range(symbols), repeat=k))).expand(len(prefixes), -1, -1)
        checkpoint = next(convergence.checkpoint_posteriors(intent, belief, suffixes, {k}, exact=True))
        full = torch.cat((prefixes[:, None].expand(-1, suffixes.shape[1], -1), suffixes), dim=2)
        expected = intent.log_likelihood(full.flatten(0, 1)).reshape(suffixes.shape[:2]).softmax(dim=1)
        torch.testing.assert_close(checkpoint.weights, expected, rtol=1e-10, atol=1e-12)
        scores, previous = convergence.head_scores(checkpoint, head, prefix_posterior, previous)
        flags = convergence.check_scores(scores, exact=True)
        assert all(not values.any() for values in flags.values())
        if scores["endpoint_floor"] is not None:
            assert (scores["endpoint_floor"] <= scores["gap"] + convergence.TOLERANCE).all()


def test_shared_mess3_prefix_report_covers_both_heads_and_all_checkpoints():
    _, cases = convergence.load_cases(CONFIG_ROOT)
    intents = [case.build() for case in cases]
    prefixes = torch.cat([convergence.sample_prefixes(case, intent, 2) for case, intent in zip(cases, intents)])
    sources = [case.name for case in cases for _ in range(2)]
    groups = [
        convergence.group_scores(convergence.evaluate_case(case, intent, prefixes, sources, draws=8))
        for case, intent in zip(cases, intents)
    ]
    report = convergence.compare_mess3(*groups)

    assert {(row["head"], row["k"]) for row in report} == set(
        product(("noisy", "identity"), convergence.HORIZONS)
    )
    assert all(row["prefixes"] == len(prefixes) for row in report)
    assert all(row["gap_mc_se"] == 0 for row in report if row["k"] <= 4)
    assert any(row["gap_mc_se"] > 0 for row in report if row["k"] > 4)
