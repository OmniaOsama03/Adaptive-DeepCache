import torch

from src.error_estimator import FeatureChangeEstimator


# Create an estimator with an example calibration factor.
estimator = FeatureChangeEstimator(calibration_factor=2.0)


# Record the latent from a full refresh.
previous_latent = torch.tensor([2.0, 4.0])

estimator.record_refresh(previous_latent)


# Estimate the change at a later denoising step.
current_latent = torch.tensor([3.0, 6.0])

estimated_change = estimator.estimate(current_latent)

print("Estimated change:", estimated_change)


# Expected result: approximately 1.0.
assert abs(estimated_change - 1.0) < 1e-5


# Simulate another full refresh.
estimator.record_refresh(current_latent)


# Comparing the same latent should produce zero change.
estimated_change = estimator.estimate(current_latent)

assert estimated_change == 0.0


# Clear the estimator's state.
estimator.reset()

assert estimator.last_refresh_latent is None


print("All estimator tests passed!")