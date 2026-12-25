def count_primes(n):
    """Number of primes strictly less than n (sieve of Eratosthenes)."""
    if n < 3:
        return 0
    composite = [False] * n
    count = 0
    for i in range(2, n):
        if composite[i]:
            continue
        count += 1
        for j in range(i * i, n, i):
            composite[j] = True
    return count
