void transpose(const int* m, int rows, int cols, int* out) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            out[j * cols + i] = m[i * cols + j];
        }
    }
}
