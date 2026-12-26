def transpose(matrix):
    """Return the transpose of a rectangular list of rows: result[j][i] == matrix[i][j]."""
    if not matrix:
        return []
    rows, cols = len(matrix), len(matrix[0])
    return [[matrix[i][j] for i in range(rows)] for j in range(cols)]
