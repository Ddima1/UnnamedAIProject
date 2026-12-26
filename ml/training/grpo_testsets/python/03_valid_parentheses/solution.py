def is_valid(s):
    """True if every bracket in s (only ()[]{} characters) is closed in the right order."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif not stack or stack.pop() != pairs[ch]:  # nothing open, or the wrong opener
            return False
    return not stack  # nothing left open
