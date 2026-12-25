def rotate(nums, k):
    """Rotate the list nums right by k >= 0 steps, in place (returns None)."""
    if not nums:
        return
    k %= len(nums)  # rotating by len(nums) is a no-op, so k may be larger
    nums[:] = nums[len(nums) - k:] + nums[:len(nums) - k]  # slice assignment changes the caller's list
