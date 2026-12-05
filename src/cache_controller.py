class RefreshController:

    def __init__(self, error_budget, max_cache_age=5, miss_factor=1.5, use_guard=True): # constructor

        # Configuration
        self.error_budget = error_budget
        self.max_cache_age = max_cache_age # Maximum number of steps between refreshes (5)
        self.miss_factor = miss_factor # How much the actual change can exceed the estimate before triggering the guard
        self.use_guard = use_guard # later, we wanna compare with vs without the guard


        # Controller state
        self.last_refresh_step = None
        self.force_next_refresh = False

    def should_refresh(self, step, estimated_change):

        # The first step must compute fresh features.
        if self.last_refresh_step is None:
            return True

        # The reliability guard may require a refresh.
        if self.force_next_refresh:
            return True

        # Do not reuse features for too many steps.
        cache_age = step - self.last_refresh_step

        if cache_age >= self.max_cache_age:
            return True

        # Refresh if the estimated change exceeds our budget.
        if estimated_change > self.error_budget:
            return True

        # Otherwise, reuse the cached features.
        return False

    def record_refresh(self, step, estimated_change=None, observed_change=None):
        # Check whether this refresh was forced by the reliability guard (remembers why the current refresh happened.).
        was_guard_refresh = self.force_next_refresh

        # Remember that a full refresh has occurred.
        self.last_refresh_step = step

        # Clear any previous guard request.
        self.force_next_refresh = False

        # A guard-forced refresh must not activate the guard again.
        if was_guard_refresh:
            return

        # We cannot check estimation accuracy without both values.
        if estimated_change is None or observed_change is None:
            return

        # Activate the guard if we underestimated significantly.
        if self.use_guard and observed_change > self.miss_factor * estimated_change:
            self.force_next_refresh = True


    def reset(self):
        # Clear the controller's state before generating a new image.
        # we don't want the controller remembering refresh decisions from a previous image.
        self.last_refresh_step = None
        self.force_next_refresh = False