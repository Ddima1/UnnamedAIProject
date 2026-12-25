def is_anagram(s, t):
    """True if t uses exactly the same letters as s, in any order."""
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    for ch in t:
        counts[ch] = counts.get(ch, 0) - 1
    return all(v == 0 for v in counts.values())  # extra letters in either string fail
