def climb_stairs(n):
    """Ways to climb n >= 1 stairs taking 1 or 2 at a time; linear time."""
    prev, cur = 1, 1
    for _ in range(2, n + 1):
        prev, cur = cur, prev + cur
    return cur
