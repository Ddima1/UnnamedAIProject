/* Index of target in the ascending array a[0..n), or -1 if it isn't there. */
int binarySearch(const int* a, int n, int target) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;   /* no overflow, unlike (lo + hi) / 2 */
        if (a[mid] == target) return mid;
        if (a[mid] < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}
