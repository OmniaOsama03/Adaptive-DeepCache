import torch


class FeatureChangeEstimator:

    def __init__(self, calibration_factor):

        self.calibration_factor = calibration_factor

        # The latent from the most recent full refresh.
        # We only update this reference during a full refresh, NOT when reusing cached features.
        self.last_refresh_latent = None


    def record_refresh(self, latent):
        self.last_refresh_latent = latent.detach().clone() # Save an independent copy of the refresh latent.


    def estimate(self, current_latent):

        # We need a previous refresh before estimating change.
        if self.last_refresh_latent is None:
            raise ValueError("No refresh latent has been recorded.")

        # Convert both tensors to float32 for the calculation.
        current = current_latent.detach().float()
        previous = self.last_refresh_latent.float()

        # Calculate the average absolute difference.
        difference = torch.abs(current - previous).mean()

        # Calculate the average magnitude of the previous latent.
        magnitude = torch.abs(previous).mean()

        # Normalize the difference.
        relative_change = difference / (magnitude + 1e-6)

        # Estimate the corresponding feature change.
        estimated_change = self.calibration_factor * relative_change

        return estimated_change.item()


    def reset(self):
        # Forget the previous refresh when starting a new image.
        self.last_refresh_latent = None

def reset(self):
    # Forget the previous refresh when starting a new image.
    self.last_refresh_latent = None
        