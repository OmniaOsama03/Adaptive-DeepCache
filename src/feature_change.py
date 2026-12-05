import torch


def calculate_feature_change(previous_feature, current_feature):

    # Convert both features to float32.
    previous = previous_feature.detach().float()
    current = current_feature.detach().float()

    # Calculate their average absolute difference.
    difference = torch.abs(current - previous).mean()

    # Calculate the magnitude of the previous feature.
    magnitude = torch.abs(previous).mean()

    # Calculate the relative feature change.
    relative_change = difference / (magnitude + 1e-6)

    return relative_change.item()