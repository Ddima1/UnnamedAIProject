def my_atoi(s):
    i = 0
    sign = 1
    if i < len(s) and s[i] == "-":
        sign = -1
        i += 1
    while i < len(s) and s[i] == " ":
        i += 1
    result = 0
    while i < len(s) and s[i].isdigit():
        result = result * 10 + int(s[i])
        i += 1
    return sign * result
