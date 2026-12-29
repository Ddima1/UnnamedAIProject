//  Python function boundaries, code extraction from replies, and splicing whole functions back
//! Python source handling with tree-sitter.
//!
//! The model is asked for whole functions, never diffs: [`extract_code`] pulls its code out of the
//! reply, and [`splice`] puts each returned function in place of the one with the same name in the
//! file (re-indented for methods), adds new top-level helpers at the end and new imports after the
//! existing ones. A reply without at least one complete, parseable function is a failed attempt,
//! as is one that would leave the file with a syntax error. The agent then builds the diff itself.

use tree_sitter::{Node, Parser, Tree};

/// A function in a Python file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncDef {
    /// `name` for a top-level function, `Class.name` for a method.
    pub name: String,
    /// Byte range of the whole definition, decorators included (starts at `@`/`def`, after the indentation).
    pub start: usize,
    pub end: usize,
    /// The indentation in front of the definition.
    pub indent: String,
    /// 1-based first and last line, for messages.
    pub first_line: usize,
    pub last_line: usize,
}

/// Why a reply couldn't be used.
#[derive(Debug, PartialEq, Eq)]
pub enum SpliceError {
    /// The reply has no complete function (only a snippet, prose, or a diff).
    NoFunction,
    /// Every function in the reply is identical to the file's.
    NoChange,
    /// The reply tried to add a test function (tests are the user's, not the model's).
    TouchesTests(String),
    /// Putting the functions in would leave the file unparseable.
    Syntax(String),
}

impl std::fmt::Display for SpliceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoFunction => write!(
                f,
                "the reply had no complete function (only a snippet, prose or a diff); \
                                         reply with the whole function, starting at its `def` line"
            ),
            Self::NoChange => write!(f, "the reply returned the function unchanged"),
            Self::TouchesTests(name) => write!(
                f,
                "the reply defined a test function ({name}); tests must not be changed or added"
            ),
            Self::Syntax(at) => write!(
                f,
                "the reply's code would leave the file with a syntax error ({at})"
            ),
        }
    }
}

fn parser() -> Parser {
    let mut p = Parser::new();
    p.set_language(&tree_sitter_python::LANGUAGE.into())
        .expect("tree-sitter-python grammar matches tree-sitter");
    p
}

/// Parse Python source (tree-sitter always returns a tree; errors are ERROR / MISSING nodes).
pub fn parse(src: &str) -> Tree {
    parser()
        .parse(src, None)
        .expect("parser has a language and no timeout")
}

/// The location of the first syntax error tree-sitter finds, if any ("line N").
pub fn syntax_error(src: &str) -> Option<String> {
    let tree = parse(src);
    let root = tree.root_node();
    if !root.has_error() {
        return None;
    }
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if n.is_error() || n.is_missing() {
            return Some(format!("line {}", n.start_position().row + 1));
        }
        let mut c = n.walk();
        let children: Vec<Node> = n.children(&mut c).collect();
        stack.extend(children.into_iter().rev());
    }
    Some("unknown position".into())
}

/// The function node inside a definition: the node itself, or a decorated definition's function.
fn function_of(node: Node) -> Option<Node> {
    match node.kind() {
        "function_definition" => Some(node),
        "decorated_definition" => node
            .child_by_field_name("definition")
            .filter(|d| d.kind() == "function_definition"),
        _ => None,
    }
}

fn text<'a>(node: Node, src: &'a str) -> &'a str {
    &src[node.start_byte()..node.end_byte()]
}

fn line_indent(src: &str, byte: usize) -> String {
    let line_start = src[..byte].rfind('\n').map(|i| i + 1).unwrap_or(0);
    src[line_start..byte]
        .chars()
        .take_while(|c| c.is_whitespace())
        .collect()
}

fn func_def(node: Node, def: Node, src: &str, class: Option<&str>) -> Option<FuncDef> {
    let name = text(def.child_by_field_name("name")?, src).to_string();
    Some(FuncDef {
        name: match class {
            Some(c) => format!("{c}.{name}"),
            None => name,
        },
        start: node.start_byte(),
        end: node.end_byte(),
        indent: line_indent(src, node.start_byte()),
        first_line: node.start_position().row + 1,
        last_line: node.end_position().row + 1,
    })
}

/// Top-level functions and methods of top-level classes, in file order. With `skip_broken`,
/// definitions containing a syntax error are left out (used on model replies).
fn collect(src: &str, tree: &Tree, skip_broken: bool) -> Vec<FuncDef> {
    let root = tree.root_node();
    let mut out = Vec::new();
    let mut cursor = root.walk();
    for child in root.children(&mut cursor) {
        if let Some(def) = function_of(child) {
            if !(skip_broken && child.has_error()) {
                out.extend(func_def(child, def, src, None));
            }
            continue;
        }
        let class = if child.kind() == "decorated_definition" {
            child.child_by_field_name("definition")
        } else {
            Some(child)
        };
        let Some(class) = class.filter(|c| c.kind() == "class_definition") else {
            continue;
        };
        let Some(class_name) = class
            .child_by_field_name("name")
            .map(|n| text(n, src).to_string())
        else {
            continue;
        };
        let Some(body) = class.child_by_field_name("body") else {
            continue;
        };
        let mut bc = body.walk();
        for member in body.children(&mut bc) {
            if let Some(def) = function_of(member) {
                if !(skip_broken && member.has_error()) {
                    out.extend(func_def(member, def, src, Some(&class_name)));
                }
            }
        }
    }
    out
}

/// Every top-level function and method in `src`.
pub fn functions(src: &str) -> Vec<FuncDef> {
    collect(src, &parse(src), false)
}

/// Top-level `import` / `from ... import` statements, as trimmed text, with the end byte of the last one.
fn imports(src: &str, tree: &Tree) -> (Vec<String>, Option<usize>) {
    let root = tree.root_node();
    let mut cursor = root.walk();
    let mut list = Vec::new();
    let mut last_end = None;
    for child in root.children(&mut cursor) {
        if matches!(
            child.kind(),
            "import_statement" | "import_from_statement" | "future_import_statement"
        ) && !child.has_error()
        {
            list.push(text(child, src).trim().to_string());
            last_end = Some(child.end_byte());
        }
    }
    (list, last_end)
}

/// Where new imports go when a file has none: after a leading module docstring, else at the top.
fn import_insert_point(tree: &Tree) -> usize {
    let root = tree.root_node();
    let mut cursor = root.walk();
    let first = root.children(&mut cursor).find(|c| c.kind() != "comment");
    match first {
        Some(n)
            if n.kind() == "expression_statement"
                && n.child(0).is_some_and(|s| s.kind() == "string") =>
        {
            n.end_byte()
        }
        _ => 0,
    }
}

/// Pull the model's code out of its reply: every ```python (or untagged) fenced block that defines
/// a function, joined; else everything after the last `Corrected code:`; else everything from the
/// first line that starts a definition or import. None if no function definition is found.
pub fn extract_code(reply: &str) -> Option<String> {
    let mut blocks = Vec::new();
    let mut current: Option<(String, Vec<&str>)> = None; // (tag, lines) of the open fence
    for line in reply.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            match current.take() {
                None => current = Some((rest.trim().to_ascii_lowercase(), Vec::new())),
                Some((tag, lines)) => {
                    if ["", "python", "py", "python3"].contains(&tag.as_str()) {
                        blocks.push(lines.join("\n"));
                    }
                }
            }
        } else if let Some((_, lines)) = current.as_mut() {
            lines.push(line);
        }
    }
    if let Some((tag, lines)) = current {
        // a fence cut off by the answer limit: keep what arrived
        if ["", "python", "py", "python3"].contains(&tag.as_str()) {
            blocks.push(lines.join("\n"));
        }
    }
    let has_def = |s: &str| {
        s.lines().any(|l| {
            let t = l.trim_start();
            t.starts_with("def ") || t.starts_with("async def ")
        })
    };
    let fenced: Vec<String> = blocks.into_iter().filter(|b| has_def(b)).collect();
    if !fenced.is_empty() {
        return Some(fenced.join("\n\n"));
    }
    if reply.contains("```") {
        return None; // fenced code, but none of it a Python function
    }
    if let Some(idx) = reply.rfind("Corrected code:") {
        let code = reply[idx + "Corrected code:".len()..]
            .trim_matches('\n')
            .to_string();
        return has_def(&code).then_some(code);
    }
    let starts = ["def ", "async def ", "class ", "@", "import ", "from "];
    let mut offset = 0;
    for line in reply.split_inclusive('\n') {
        if starts.iter().any(|s| line.starts_with(s)) {
            let code = reply[offset..].to_string();
            return has_def(&code).then_some(code);
        }
        offset += line.len();
    }
    None
}

/// Re-indent a definition taken from the reply (whose first line starts at column `from_col`) so its
/// body lines sit under `indent`. The first line gets no indent: it replaces text after the indentation.
fn reindent(def_text: &str, from_col: usize, indent: &str) -> String {
    let mut out = String::new();
    for (i, line) in def_text.split('\n').enumerate() {
        if i == 0 {
            out.push_str(line);
            continue;
        }
        out.push('\n');
        if line.trim().is_empty() {
            continue; // keep blank lines blank, without trailing whitespace
        }
        let strip = line
            .chars()
            .take(from_col)
            .take_while(|c| *c == ' ' || *c == '\t')
            .count();
        out.push_str(indent);
        out.push_str(&line[strip..]);
    }
    out
}

/// Put the reply's functions into `original`. Returns the new source and the changed function names.
pub fn splice(original: &str, reply_code: &str) -> Result<(String, Vec<String>), SpliceError> {
    let orig_tree = parse(original);
    let orig_funcs = collect(original, &orig_tree, false);
    let reply_tree = parse(reply_code);
    let reply_funcs = collect(reply_code, &reply_tree, true);
    if reply_funcs.is_empty() {
        return Err(SpliceError::NoFunction);
    }

    let mut edits: Vec<(usize, usize, String)> = Vec::new(); // (start, end, replacement) in `original`
    let mut changed = Vec::new();
    let mut appended = Vec::new();
    let mut unchanged = 0;
    for rf in &reply_funcs {
        let short = rf.name.rsplit('.').next().unwrap_or(&rf.name);
        let reply_text = &reply_code[rf.start..rf.end];
        let col = rf.indent.chars().count();
        // same qualified name, else a bare `def x` matching exactly one method `C.x`
        let target = orig_funcs.iter().find(|f| f.name == rf.name).or_else(|| {
            if rf.name.contains('.') {
                return None;
            }
            let mut methods = orig_funcs
                .iter()
                .filter(|f| f.name.rsplit('.').next() == Some(short) && f.name.contains('.'));
            match (methods.next(), methods.next()) {
                (Some(m), None) => Some(m),
                _ => None,
            }
        });
        match target {
            Some(t) => {
                let new_text = reindent(reply_text, col, &t.indent);
                if new_text == original[t.start..t.end] {
                    unchanged += 1;
                    continue;
                }
                if edits.iter().any(|(s, _, _)| *s == t.start) {
                    continue; // the reply defined the same function twice: keep the first
                }
                edits.push((t.start, t.end, new_text));
                changed.push(t.name.clone());
            }
            None => {
                if short.starts_with("test") {
                    return Err(SpliceError::TouchesTests(rf.name.clone()));
                }
                if rf.name.contains('.') {
                    continue; // a method of a class the file doesn't have: ignore
                }
                appended.push(reindent(reply_text, col, ""));
                changed.push(format!("{} (new)", rf.name));
            }
        }
    }
    if edits.is_empty() && appended.is_empty() {
        return Err(if unchanged > 0 {
            SpliceError::NoChange
        } else {
            SpliceError::NoFunction
        });
    }

    // imports the reply uses that the file doesn't have yet
    let (orig_imports, last_import_end) = imports(original, &orig_tree);
    let (reply_imports, _) = imports(reply_code, &reply_tree);
    let new_imports: Vec<String> = reply_imports
        .into_iter()
        .filter(|i| !orig_imports.contains(i))
        .collect();
    if !new_imports.is_empty() {
        let (at, text) = match last_import_end {
            Some(end) => (end, format!("\n{}", new_imports.join("\n"))),
            None => {
                let at = import_insert_point(&orig_tree);
                if at == 0 {
                    (0, format!("{}\n\n", new_imports.join("\n")))
                } else {
                    (at, format!("\n\n{}", new_imports.join("\n")))
                }
            }
        };
        edits.push((at, at, text));
    }

    edits.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1))); // apply back to front so offsets stay valid
    let mut out = original.to_string();
    for (start, end, text) in edits {
        out.replace_range(start..end, &text);
    }
    if !appended.is_empty() {
        let body = out.trim_end().to_string();
        out = format!("{body}\n\n\n{}\n", appended.join("\n\n\n"));
    }
    if let Some(at) = syntax_error(&out) {
        return Err(SpliceError::Syntax(at));
    }
    Ok((out, changed))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "import math\n\n\ndef add(a, b):\n    return a - b\n\n\nclass Stack:\n    def __init__(self):\n        self.items = []\n\n    @property\n    def top(self):\n        return self.items[0]\n";

    #[test]
    fn finds_functions_and_methods() {
        let names: Vec<String> = functions(FILE).into_iter().map(|f| f.name).collect();
        assert_eq!(names, ["add", "Stack.__init__", "Stack.top"]);
        let top = functions(FILE)
            .into_iter()
            .find(|f| f.name == "Stack.top")
            .unwrap();
        assert_eq!(top.indent, "    ");
        assert!(FILE[top.start..].starts_with("@property"));
    }

    #[test]
    fn replaces_a_top_level_function() {
        let (out, changed) = splice(FILE, "def add(a, b):\n    return a + b\n").unwrap();
        assert!(out.contains("return a + b") && !out.contains("return a - b"));
        assert_eq!(changed, ["add"]);
    }

    #[test]
    fn replaces_a_method_given_bare_or_inside_its_class() {
        let bare = "@property\ndef top(self):\n    return self.items[-1]\n";
        let (out, _) = splice(FILE, bare).unwrap();
        assert!(
            out.contains("    @property\n    def top(self):\n        return self.items[-1]"),
            "{out}"
        );
        let wrapped =
            "class Stack:\n    @property\n    def top(self):\n        return self.items[-1]\n";
        let (out2, changed) = splice(FILE, wrapped).unwrap();
        assert_eq!(out, out2);
        assert_eq!(changed, ["Stack.top"]);
    }

    #[test]
    fn adds_missing_imports_and_new_helpers() {
        let reply = "import functools\n\ndef add(a, b):\n    return _plus(a, b)\n\ndef _plus(a, b):\n    return a + b\n";
        let (out, changed) = splice(FILE, reply).unwrap();
        assert!(out.starts_with("import math\nimport functools\n"), "{out}");
        assert!(out
            .trim_end()
            .ends_with("def _plus(a, b):\n    return a + b"));
        assert_eq!(changed, ["add", "_plus (new)"]);
    }

    #[test]
    fn a_snippet_is_not_a_function() {
        assert_eq!(splice(FILE, "return a + b\n"), Err(SpliceError::NoFunction));
        assert_eq!(
            splice(FILE, "def add(a, b):\n    return (a +\n"),
            Err(SpliceError::NoFunction)
        ); // broken def is skipped
    }

    #[test]
    fn unchanged_and_test_functions_are_refused() {
        assert_eq!(
            splice(FILE, "def add(a, b):\n    return a - b\n"),
            Err(SpliceError::NoChange)
        );
        assert!(matches!(
            splice(FILE, "def test_add():\n    assert True\n"),
            Err(SpliceError::TouchesTests(_))
        ));
    }

    #[test]
    fn extracts_code_from_fences_corrected_code_or_bare_defs() {
        let fenced =
            "The bug is the minus.\n```python\ndef add(a, b):\n    return a + b\n```\nDone.";
        assert_eq!(
            extract_code(fenced).unwrap(),
            "def add(a, b):\n    return a + b"
        );
        let corrected = "It subtracts.\n\nCorrected code:\ndef add(a, b):\n    return a + b\n";
        assert!(extract_code(corrected).unwrap().starts_with("def add"));
        let bare = "Here you go:\ndef add(a, b):\n    return a + b\n";
        assert!(extract_code(bare).unwrap().starts_with("def add"));
        assert_eq!(extract_code("Change `-` to `+` on line 2."), None);
        assert_eq!(
            extract_code("```diff\n-    return a - b\n+    return a + b\n```"),
            None
        );
        let cut_off = "```python\ndef add(a, b):\n    return a + b\n"; // answer limit hit inside the fence
        assert!(extract_code(cut_off).is_some());
    }

    #[test]
    fn syntax_errors_are_located() {
        assert_eq!(syntax_error("def f():\n    return 1\n"), None);
        assert!(syntax_error("def f(:\n    return 1\n").is_some());
    }
}
