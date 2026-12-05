import torch

from src.feature_change import calculate_feature_change


previous = torch.tensor([2.0, 4.0])
current = torch.tensor([3.0, 6.0])


# Expected relative change: 1.5 / 3 = 0.5
change = calculate_feature_change(previous, current)

assert abs(change - 0.5) < 1e-5


# Identical features should have zero change.
same_change = calculate_feature_change(previous, previous)

assert same_change == 0.0


print("All feature-change tests passed!")