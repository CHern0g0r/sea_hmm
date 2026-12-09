from pathlib import Path

import torch

from sea_hmm.experiments import exp2, exp5
from sea_hmm.experiments.ensemble import prefix_scores
from sea_hmm.experiments.training import _training_batches

CONFIG = Path(__file__).resolve().parents[1] / "cfg"


def test_production_matrix_and_seeded_subsets(tmp_path):
    suite = exp5.load_suite(tmp_path, CONFIG, "production")
    cells = suite.cells()
    assert len(cells) == 96
    assert sum(cell.members for cell in cells) == 3840
    subsets = list(exp5.member_subsets(suite, cells[0]))
    assert subsets == list(exp5.member_subsets(suite, cells[0]))
    assert len(subsets) == 601
    assert all(len(set(ids)) == size for size, _, ids in subsets)
    assert subsets[-1] == (40, 0, list(range(40)))


def test_member_shuffles_and_nested_cohorts(tmp_path):
    suite = exp5.load_suite(tmp_path, CONFIG, "smoke")
    small = exp2.Cell("anchored_mess3", "lstm", 16, 4)
    large = exp2.Cell("anchored_mess3", "transformer", 32, 4)
    intent = suite.cases[small.process].build()
    small_cfg, small_pool = suite.config(small)
    large_cfg, large_pool = suite.config(large)
    small_train, small_val, small_test = exp2.fixed_splits(intent, small_cfg, small_pool)
    large_train, large_val, large_test = exp2.fixed_splits(intent, large_cfg, large_pool)
    assert small_cfg.data.dataset_path == large_cfg.data.dataset_path
    assert torch.equal(small_train.observations, large_train.observations[:16])
    assert torch.equal(small_val.targets, large_val.targets)
    assert torch.equal(small_test.observations, large_test.observations)

    def order(stream):
        return torch.cat([b.observations for b in _training_batches(intent, large_cfg, large_train, 1, stream)])

    assert torch.equal(order("member:0"), order("member:0"))
    assert not torch.equal(order("member:0"), order("member:1"))


def test_risk_decomposition_and_selection():
    predictions = torch.tensor([[[.8, .2], [.2, .8]]], dtype=torch.float64)
    truth = predictions.mean(dim=1)
    scores = prefix_scores(predictions.log(), truth)
    assert torch.allclose(scores["ensemble_kl"], torch.zeros_like(scores["ensemble_kl"]), atol=1e-14)
    assert scores["member_kl"].item() > 0
    expected_bald = (predictions * (predictions.log() - truth[:, None].log())).sum(-1).mean(1)
    assert torch.allclose(scores["bald"], expected_bald)
    identical = prefix_scores(predictions[:, :1].expand(-1, 2, -1).log())
    assert identical["bald"].item() < 1e-14

    rows = [
        {"members": 2, "spearman_member_kl": .79, "bald_cv": .05, "defined_member_correlations": 100, "draws": 100},
        {"members": 3, "spearman_member_kl": .79, "bald_cv": .04, "defined_member_correlations": 100, "draws": 100},
        {"members": 40, "spearman_member_kl": .8},
    ]
    assert exp5.select_size(rows, (2, 3, 40)) == (3, None)
    rows[1]["defined_member_correlations"] = 99
    assert exp5.select_size(rows, (2, 3, 40)) == (40, "no_smaller_size_qualified")
    rows[-1]["spearman_member_kl"] = None
    assert exp5.select_size(rows, (2, 3, 40)) == (40, "nonpositive_or_undefined_full_pool_spearman")
