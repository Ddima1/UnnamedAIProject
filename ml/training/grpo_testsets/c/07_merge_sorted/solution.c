/* Merge ascending a[0..n) and b[0..m) into out[0..n+m), ascending. */
void merge(const int* a, int n, const int* b, int m, int* out) {
    int i = 0, j = 0, k = 0;
    while (i < n && j < m) {
        if (a[i] <= b[j]) out[k++] = a[i++];
        else out[k++] = b[j++];
    }
    while (i < n) out[k++] = a[i++];   /* copy whichever tail is left */
    while (j < m) out[k++] = b[j++];
}
