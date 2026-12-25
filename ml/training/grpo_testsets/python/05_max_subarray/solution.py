def max_sub_array(nums):
    """Largest sum of a non-empty contiguous run of nums (Kadane)."""
    best = current = nums[0]  # start from a real element, so all-negative input works
    for x in nums[1:]:
        current = max(current + x, x)
        best = max(best, current)
    return best
