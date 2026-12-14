import torch

from shared_autonomy.learned_intent_decoder import CandidateGRUIntentDecoder


def test_decoder_shapes_and_inactive_mask():
    model = CandidateGRUIntentDecoder(trajectory_hidden_dim=12, candidate_hidden_dim=8)
    trajectory = torch.randn(3, 9, 6)
    candidates = torch.randn(3, 7, 2)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[:, -2:] = False
    logits = model(trajectory, candidates, mask)
    assert logits.shape == (3, 9, 7)
    assert torch.all(logits[:, :, -2:] < -1.0e8)


def test_decoder_is_candidate_permutation_equivariant():
    torch.manual_seed(7)
    model = CandidateGRUIntentDecoder(dropout=0.0).eval()
    trajectory = torch.randn(2, 5, 6)
    candidates = torch.randn(2, 7, 2)
    mask = torch.ones(2, 7, dtype=torch.bool)
    permutation = torch.tensor([4, 1, 6, 0, 3, 5, 2])
    original = model(trajectory, candidates, mask)
    permuted = model(trajectory, candidates[:, permutation], mask[:, permutation])
    assert torch.allclose(permuted, original[:, :, permutation], atol=1e-6)

