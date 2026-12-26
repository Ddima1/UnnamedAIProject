def longest_common_prefix(strs):
    """Longest prefix shared by every string in strs; "" for an empty list."""
    if not strs:
        return ""
    prefix = strs[0]
    for s in strs[1:]:
        while not s.startswith(prefix):
            prefix = prefix[:-1]
    return prefix
