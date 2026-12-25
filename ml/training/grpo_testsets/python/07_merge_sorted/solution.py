def merge(a, b):
    """Return a new ascending list with every element of ascending lists a and b."""
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            result.append(a[i])
            i += 1
        else:
            result.append(b[j])
            j += 1
    result += a[i:]  # copy whichever tail is left
    result += b[j:]
    return result
