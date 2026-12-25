def is_palindrome(s):
    i, j = 0, len(s) - 1
    while i < j:
        if s[i] == " ":
            i += 1
            continue
        if s[j] == " ":
            j -= 1
            continue
        if s[i] =! s[j]:
            return False
        i += 1
        j -= 1
    return True
