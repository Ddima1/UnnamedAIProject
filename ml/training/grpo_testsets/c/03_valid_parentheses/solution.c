#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/* True if every bracket in s (only ()[]{} characters) is closed in the right order. */
bool isValid(const char* s) {
    size_t n = strlen(s);
    char* stack = malloc(n + 1);
    int top = 0;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (c == '(' || c == '[' || c == '{') {
            stack[top++] = c;
        } else {
            if (top == 0) {   /* a closer with nothing open */
                free(stack);
                return false;
            }
            char open = stack[--top];
            if ((c == ')' && open != '(') || (c == ']' && open != '[') || (c == '}' && open != '{')) {
                free(stack);
                return false;
            }
        }
    }
    bool ok = top == 0;   /* nothing left open */
    free(stack);
    return ok;
}
