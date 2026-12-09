import time

from DeepCache import DeepCacheSDHelper
from src.feature_change import calculate_feature_change


class AdaptiveDeepCacheHelper(DeepCacheSDHelper): # inherits the existing functionality of DeepCacheSDHelper

    def __init__(self, pipe, controller, estimator, record_feature_changes=True):

        # Initialize the original DeepCache helper.
        super().__init__(pipe=pipe)

        self.controller = controller
        self.estimator = estimator

        # Allow experiments to disable unnecessary feature comparisons (used to evaluate the diff budget values).
        self.record_feature_changes = record_feature_changes

        # Information about the current denoising step.
        self.step = 0
        self.refresh_this_step = True

        # Record refresh steps for testing.
        self.refresh_steps = []

        # Record the controller's decisions at every denoising step (just for additional analysis)
        self.step_records = []

    def enable(self):

        # Start each generation with a clean state.
        self.controller.reset()
        self.estimator.reset()

        self.step = 0
        self.refresh_this_step = True
        self.refresh_steps = []

        # Clear the previous generation's records.
        self.step_records = []

        # Enable DeepCache's original caching functionality.
        super().enable()


    def wrap_unet_forward(self):

        # Normally, when Stable Diffusion calls the U-Net, its original forward() method executes.
        # We save that method, then replace it with our own below.
        original_forward = self.pipe.unet.forward

        # DeepCache needs this to restore the original method.
        # Saves the original U-Net forward method in a Python dictionary before we replace it with a modified version.
        self.function_dict["unet_forward"] = original_forward

        def adaptive_forward(*args, **kwargs):

            # Receives the same arguments that the U-Net normally receives
            current_latent = args[0]

            # Measure the time required to make a refresh decision.
            decision_start = time.perf_counter()

            # Estimate how much the cached features have changed.
            if self.step == 0:
                estimated_change = 0.0
            else:
                estimated_change = self.estimator.estimate(current_latent)

            # Remember whether the guard requested this refresh.
            guard_forced = self.controller.force_next_refresh

            # Make one refresh decision for this denoising step.
            self.refresh_this_step = self.controller.should_refresh(
                self.step,
                estimated_change
            )

            decision_seconds = time.perf_counter() - decision_start

            # Identify the middle-block feature stored by DeepCache.
            middle_block_key = ("mid", "mid_block", 0, 0)

            # Keep the previous feature before a full refresh replaces it.
            old_feature = None

            if self.refresh_this_step and self.record_feature_changes:
                old_feature = self.cached_output.get(middle_block_key)

            # Execute the U-Net using DeepCache's wrapped blocks. Pass same arguments to original forward method
            output = original_forward(*args, **kwargs)

            # No observed feature change is available during cached steps.
            observed_change = None

            # No update is needed when features are reused.
            update_seconds = 0.0

            # If we refreshed, update the controller and estimator.
            if self.refresh_this_step:
                
                update_start = time.perf_counter()

                # Compare features only if a previous refresh exists.
                if old_feature is not None:

                    new_feature = self.cached_output[middle_block_key]

                    observed_change = calculate_feature_change(
                        old_feature,
                        new_feature
                    )

                # Inform the controller about the refresh and observed change.
                self.controller.record_refresh(
                    step=self.step,
                    estimated_change=estimated_change,
                    observed_change=observed_change
                )

                # Save the input latent as our new reference.
                self.estimator.record_refresh(current_latent)

                self.refresh_steps.append(self.step)

                update_seconds = time.perf_counter() - update_start


            # Record what happened during this denoising step.
            self.step_records.append({
                "step": self.step,
                "estimated_change": estimated_change,
                "refreshed": self.refresh_this_step,
                "observed_change": observed_change,
                "guard_forced": guard_forced,
                "guard_activated": self.controller.force_next_refresh,
                "decision_seconds": decision_seconds,
                "update_seconds": update_seconds
            })

            # Move to the next denoising step.
            self.step += 1

            return output

        # Replace the U-Net forward method with our wrapper.
        self.pipe.unet.forward = adaptive_forward


    #Overriden
    def is_skip_step(self, block_i, layer_i, blocktype="down"):

        # During a refresh, execute every block normally.
        if self.refresh_this_step:
            return False

        # Otherwise, follow DeepCache's original branch-selection rules.
        cache_block = self.params["cache_block_id"]
        cache_layer = self.params["cache_layer_id"]

        # Skip blocks deeper than the caching boundary,
        # including the middle block of the U-Net.
        if block_i > cache_block or blocktype == "mid":
            return True

        # Always recompute blocks shallower than the caching boundary.
        if block_i < cache_block:
            return False

        # At this point, block_i == cache_block.
        # For encoder blocks, skip layers at or beyond the caching boundary.
        if blocktype == "down":
            return layer_i >= cache_layer

        # For decoder blocks, skip layers beyond the caching boundary,
        # but recompute the layer at the boundary itself.
        return layer_i > cache_layer