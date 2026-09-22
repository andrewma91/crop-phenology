import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.losses import DistributionalAlignmentLoss, SupervisedProgressLoss, TemporalRankingLoss


def test_supervised_loss_matches_hand_computed_huber():
    loss_fn = SupervisedProgressLoss(delta=0.1)
    predictions = torch.tensor([0.5, 0.3])
    labels = torch.tensor([0.5, 0.9])
    mask = torch.tensor([True, True])
    result = loss_fn(predictions, labels, mask).item()
    assert abs(result- 0.0275) < 1e-5, f"expected 0.0275, got {result}"


def test_supervised_loss_ignores_unmasked_entries():
    loss_fn = SupervisedProgressLoss(delta=0.1)
    predictions = torch.tensor([0.5, 999.0])
    labels = torch.tensor([0.5, -999.0])
    mask = torch.tensor([True, False])
    result = loss_fn(predictions, labels, mask).item()
    assert abs(result - 0.0)<1e-6, f"masked-out garbage leaked into loss: {result}"


def test_ranking_loss_correctly_ordered_pair_is_free():
    loss_fn =TemporalRankingLoss(margin=0.02)
    predictions = torch.tensor([0.3, 0.5])
    pairs = torch.tensor([[0, 1]])
    result = loss_fn(predictions, pairs).item()
    assert abs(result - 0.0)< 1e-6, f"correctly-ordered pair should cost 0, got {result}"


def test_ranking_loss_reversed_pair_is_penalized_correctly():
    loss_fn = TemporalRankingLoss(margin=0.02)
    predictions = torch.tensor([0.6, 0.3])
    pairs=torch.tensor([[0, 1]])
    result = loss_fn(predictions, pairs).item()
    assert abs(result-0.32)<1e-5, f"expected 0.32, got {result}"


def test_ranking_loss_equal_predictions_still_pay_the_margin():
    loss_fn = TemporalRankingLoss(margin=0.02)
    predictions = torch.tensor([0.5,0.5])
    pairs = torch.tensor([[0, 1]])
    result = loss_fn(predictions, pairs).item()
    assert abs(result -0.02)<1e-6, f"expected 0.02, got {result}"


def test_distributional_loss_matches_hand_computed_group_means():
    loss_fn = DistributionalAlignmentLoss()
    predictions = torch.tensor([0.2, 0.4, 0.6, 0.8])
    group_keys ["A","A","B","B"]
    target_lookup={"A":0.5,"B":0.5}
    result = loss_fn(predictions, group_keys,target_lookup).item()
    assert abs(result - 0.04)<1e-5,f"expected 0.04, got {result}"


def test_distributional_loss_ignores_keys_not_in_target_lookup():
    loss_fn = DistributionalAlignmentLoss()
    predictions = torch.tensor([0.2, 0.9])
    group_keys=["A", "C"]
    target_lookup={"A": 0.2}
    result = loss_fn(predictions,group_keys, target_lookup).item()
    assert abs(result-0.0)< 1e-6, f"expected 0 (only A matches, and A's mean equals its target), got {result}"


def test_combined_loss_backward_survives_when_every_term_is_empty():
    from models.losses import CombinedPhenologyLoss

    loss_fn = CombinedPhenologyLoss(weights={"supervised": 1.0, "temporal_rank": 0.5, "pseudo_label": 0.25, "distributional": 0.25})
    predictions = torch.tensor([0.3, 0.5, 0.7], requires_grad=True)
    labels = torch.zeros(3)
    label_mask = torch.zeros(3, dtype=torch.bool)
    rank_pairs = torch.zeros((0, 2), dtype=torch.long)
    pseudo_labels = torch.zeros(3)
    pseudo_mask = torch.zeros(3, dtype=torch.bool)

    losses = loss_fn(predictions, labels, label_mask, rank_pairs, pseudo_labels=pseudo_labels, pseudo_mask=pseudo_mask, group_keys=["A", "B", "C"], target_lookup={})
    assert losses["total"].item() == 0.0
    assert losses["total"].requires_grad, "must stay connected to graph even when value is 0"
    losses["total"].backward()
    assert torch.equal(predictions.grad, torch.zeros(3))


if __name__ == "__main__":
    test_supervised_loss_matches_hand_computed_huber()
    test_supervised_loss_ignores_unmasked_entries()
    test_ranking_loss_correctly_ordered_pair_is_free()
    test_ranking_loss_reversed_pair_is_penalized_correctly()
    test_ranking_loss_equal_predictions_still_pay_the_margin()
    test_distributional_loss_matches_hand_computed_group_means()
    test_distributional_loss_ignores_keys_not_in_target_lookup()
    test_combined_loss_backward_survives_when_every_term_is_empty()
    print("All loss tests passed!")
