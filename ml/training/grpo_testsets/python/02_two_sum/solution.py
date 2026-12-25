def two_sum(nums, target):
    """Return [i, j] (i < j) with nums[i] + nums[j] == target, or [-1, -1]."""
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] + nums[j] == target:
                return [i, j]
    return [-1, -1]
