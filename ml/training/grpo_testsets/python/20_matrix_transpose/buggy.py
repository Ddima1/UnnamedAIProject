def transpose(matrix):
    return [[matrix[j][i] for j in range(len(matrix[0]))] for i in range(len(matrix))]
