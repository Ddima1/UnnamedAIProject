int binarySearch(const int* a, int n, int target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (a[mid] == target) return mid;
        if (a[mid] < target) lo = mid;
        else hi = mid - 1;
    }
    return -1;
}
