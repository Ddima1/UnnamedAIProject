/* Largest sum of a non-empty contiguous run of nums[0..n), n >= 1 (Kadane). */
int maxSubArray(const int* nums, int n) {
    int best = nums[0];      /* start from a real element, so all-negative input works */
    int current = nums[0];
    for (int i = 1; i < n; i++) {
        current = current + nums[i] > nums[i] ? current + nums[i] : nums[i];
        if (current > best) best = current;
    }
    return best;
}
