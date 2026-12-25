#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

bool isValid(const char* s) {
    size_t n = strlen(s);
    char* stack = malloc(n + 1);
    int top = 0;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (c == '(' || c == '[' || c == '{') {
            stack[top++] = c;
        } else {
            char open = stack[--top];
            if ((c == ')' && open != '(') || (c == ']' && open != '[') || (c == '}' && open != '{')) {
                free(stack);
                return false;
            }
        }
    }
    free(stack);
    return true;
}
