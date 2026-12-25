/* Write the indices of the two numbers that add up to target into out[0] < out[1];
 * {-1, -1} if no pair does. */
void twoSum(int* nums, int numsSize, int target, int* out) {
    out[0] = -1;
    out[1] = -1;
    for (int i = 0; i < numsSize; i++) {
        for (int j = i + 1; j < numsSize; j++) {
            if (nums[i] + nums[j] == target) {
                out[0] = i;
                out[1] = j;
                return;
            }
        }
    }
}
