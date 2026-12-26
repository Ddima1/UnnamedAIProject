/* Transpose the rows x cols matrix m (row-major) into out, which becomes cols x rows (row-major). */
void transpose(const int* m, int rows, int cols, int* out) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            out[j * rows + i] = m[i * cols + j];   /* out has rows columns, not cols */
        }
    }
}
