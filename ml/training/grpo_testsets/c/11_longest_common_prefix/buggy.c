void longestCommonPrefix(char** strs, int n, char* out) {
    int len = 0;
    while (strs[0][len] != '\0') {
        char c = strs[0][len];
        for (int i = 1; i < n, i++) {
            if (strs[i][len] != c) {
                return;
            }
        }
        out[len] = c;
        len++;
    }
    out[len] = '\0';
}
