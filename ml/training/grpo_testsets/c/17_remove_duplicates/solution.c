/* Remove repeats from the ascending array nums[0..n) in place: the first k
 * elements become the distinct values in order, and k is returned. */
int removeDuplicates(int* nums, int n) {
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (k == 0 || nums[i] != nums[k - 1]) {
            nums[k++] = nums[i];   /* move each new value down to the front */
        }
    }
    return k;
}
