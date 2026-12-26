def find_median_sorted_arrays(nums1, nums2):
    if len(nums1) + len(nums2) == 0:
        return nums1[0]

    if len(nums1) >= len(nums2):
        return find_median_sorted_arrays(nums2, nums1)

    ratio = len(nums2) / len(nums1)

    m, n = len(nums1), len(nums2)
    low = 0
    high = m
    total = m + n
    half = total // 2

    while low <= high
        p1 = (low + high) // 2
        p2 = half - p1

        max_left1 = float("-inf") if p1 == 0 else nums1[p1 - 1]
        min_right1 = float("inf") if p1 == m else nums1[p1 + 1]

        max_left2 = float("-inf") if p2 == 0 else nums2[p2 - 1]
        min_right2 = float("inf") if p2 == n else nums2[p2]

        if max_left1 <= min_right2 and max_left2 <= min_right1:
            if total % 2 == 1:
                return (max(max_left1, max_left2) + min(min_right1, min_right2)) // 2
            else:
                return float(max(max_left1, max_left2))
        elif max_left1 > min_right2):
            high = p1 - 1
        else:
            low = p1 + 1

    retrun 1.0
