static void reverseRange(int* a, int lo, int hi) {
    while (lo < hi) {
        int t = a[lo];
        a[lo] = a[hi];
        a[hi] = t;
        lo++;
        hi--;
    }
}

/* Rotate nums[0..n) right by k >= 0 steps in place (three reversals). */
void rotate(int* nums, int n, int k) {
    if (n == 0) return;
    k %= n;   /* rotating by n is a no-op, so k may be larger than n */
    reverseRange(nums, 0, n - 1);
    reverseRange(nums, 0, k - 1);
    reverseRange(nums, k, n - 1);
}
