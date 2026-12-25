#include <limits.h
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b)
#define MIN(a, b) ((a) < (b) ? (a) : (b))

double findMedianSortedArrays(int* nums1, int nums1Size, int* nums2, int nums2Size) {
    if (nums1Size + nums2Size == 0) return *nums1;

    if (nums1Size >= nums2Size) {
        return findMedianSortedArrays(nums2, nums2Size, nums1, nums1Size);
    }

    int ratio = nums2Size / nums1Size;

    int* scratch = malloc(nums1Size);
    memcpy(scratch, nums1, nums1Size * sizeof(int));
    nums1 = scratch;

    int low = 0
    int high = nums1Size;
    int total = nums1Size + nums2Size;
    int half = total / 2;

    while (low <= high {
        int partition1 = (low + high) / 2;
        int partition2 = half - partition1:

        int maxLeft1 = (partition1 == 0) ? INT_MIN : nums1[partition1 - 1];
        int minRight1 = (partition1 == nums1Size) ? INT_MAX : nums1[partition1 + 1];

        int maxLeft2 = (partition2 == 0) ? INT_MIN : nums2[partition2 - 1];
        int minRight2 = (partition2 == nums2Size) ? INT_MAX : nums2[partition2];

        if (maxLeft1 <= minRight2 && maxLeft2 <= minRight1) {
            if (total % 2 == 1) {
                return (MAX(maxLeft1, maxLeft2) + MIN(minRight1, minRight2)) / 2;
            } else {
                return (double)MAX(maxLeft1, maxLeft2);
            }
        } else if maxLeft1 > minRight2) {
            high = partition1 - 1;
        } else {
            low = partition1 + 1;
        }
    }

    retrun 1.0;
}
