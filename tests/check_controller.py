from src.cache_controller import RefreshController

# Create a controller with an example budget.
controller = RefreshController(error_budget=0.5)

# Step 0: The first step must refresh.
assert controller.should_refresh(0, 0.0) # step, estimated_change

controller.record_refresh(step=0)

# Step 1: Estimated change is within budget.
assert not controller.should_refresh(1, 0.2) # step, estimated_change


# Step 2: Estimated change exceeds budget.
assert controller.should_refresh(2, 0.7)

# The actual change was much larger than estimated.
controller.record_refresh(
    step=2,
    estimated_change=0.7,
    observed_change=1.2
)


# Step 3: The reliability guard forces another refresh.
assert controller.should_refresh(3, 0.1)

controller.record_refresh(step=3)


# Step 4: Normal adaptive decisions resume.
assert not controller.should_refresh(4, 0.1)


# Check the maximum cache age separately.
other_controller = RefreshController(error_budget=0.5)

other_controller.record_refresh(step=0)

assert other_controller.should_refresh(5, 0.1)


# Verify that a guard-forced refresh cannot activat another guard-forced refresh immediately.

guard_controller = RefreshController(
    error_budget=1e6,
    max_cache_age=5,
    miss_factor=0.0,
    use_guard=True
)

guard_controller.record_refresh(step=0)

# Simulate an ordinary refresh with underestimation.
guard_controller.record_refresh(
    step=5,
    estimated_change=0.1,
    observed_change=0.3
)

assert guard_controller.force_next_refresh

# The guard forces a refresh at step 6.
assert guard_controller.should_refresh(6, 0.1)

# Even if we underestimate again, this forced refresh
# must not trigger another immediate guard refresh.
guard_controller.record_refresh(
    step=6,
    estimated_change=0.1,
    observed_change=0.3
)

assert not guard_controller.force_next_refresh

# should return to ordinary adaptive decisions.
assert not guard_controller.should_refresh(7, 0.1)

print("Guard recovery test PASSED!")


print("All controller tests passed!")