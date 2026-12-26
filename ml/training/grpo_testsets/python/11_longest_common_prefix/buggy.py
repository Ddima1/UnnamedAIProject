def longest_common_prefix(strs):
    prefix = strs[0]
    for s in strs[1:]:
        for i in range(len(prefix)):
            if i >= len(s) or s[i] != prefix[i]:
                prefix = prefix[:i]
                break
   return prefix
