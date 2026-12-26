def remove_duplicates(nums):
    """Remove repeats from the ascending list nums in place: the first k items become
    the distinct values in order, and k is returned."""
    k = 0
    for x in nums:
        if k == 0 or x != nums[k - 1]:
            nums[k] = x  # move each new value down to the front
            k += 1
    return k
