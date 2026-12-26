/* Write the longest prefix shared by strs[0..n) into out (the caller makes it
 * big enough); "" when n == 0. */
void longestCommonPrefix(char** strs, int n, char* out) {
    out[0] = '\0';
    if (n == 0) return;
    int len = 0;
    while (strs[0][len] != '\0') {
        char c = strs[0][len];
        for (int i = 1; i < n; i++) {
            if (strs[i][len] != c) {
                out[len] = '\0';   /* terminate before returning early */
                return;
            }
        }
        out[len] = c;
        len++;
    }
    out[len] = '\0';
}
