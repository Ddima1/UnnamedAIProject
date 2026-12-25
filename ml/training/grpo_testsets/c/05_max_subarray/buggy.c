int maxSubArray(const int* nums, int n) {
    int best = 0;
    int current = 0;
    for (int i = 0; i < n; i++) {
        current += nums[i];
        if (current < 0) current = 0;
        if (current > best) best = current;
    }
    return best;
}
