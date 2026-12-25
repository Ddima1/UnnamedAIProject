def max_sub_array(nums):
    best = 0
    current = 0
    for x in nums:
        current += x
        if current < 0:
            current = 0
        best = max(best, current)
    return best
