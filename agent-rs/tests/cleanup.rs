//! What the Ctrl+C handler does, without sending a real signal: [`cleanup::run`] must delete a
//! scratch copy whose destructor never runs (the process exits from the handler).

use camilla_agent::{cleanup, scratch::Scratch};

#[test]
fn cleanup_removes_scratch_copies_whose_destructor_never_runs() {
    let project = tempfile::tempdir().unwrap();
    std::fs::write(
        project.path().join("calc.py"),
        "def add(a, b):\n    return a - b\n",
    )
    .unwrap();
    let scratch = Scratch::create(&project.path().canonicalize().unwrap()).unwrap();
    let dir = scratch.path().to_path_buf();
    assert!(dir.join("calc.py").exists());
    std::mem::forget(scratch); // as on a real Ctrl+C
    let (_, removed) = cleanup::run();
    assert_eq!(removed, 1);
    assert!(!dir.exists());
    assert!(
        project.path().join("calc.py").exists(),
        "the project itself is untouched"
    );
}
