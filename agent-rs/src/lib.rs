//! Agent: fixes code in a user's project without touching it until they agree.
//!
//! One task goes through these steps (the plan's workflow, Phase 1 = everything but step 4):
//!
//! 1. A front end ([`session::Frontend`]) gives the agent a task.
//! 2. [`scratch`] copies the project, uncommitted changes included, to a temporary folder.
//! 3. [`sandbox`] runs the project's tests there first, to record what already fails.
//! 4. [`context`] picks the one file and the functions the task is about, within the model's
//!    context budget, or says the task is too big.
//! 5. [`prompt`] asks the model ([`model`], [`ollama`]) for whole functions; [`python`] splices
//!    them into the scratch copy (a reply that is only a snippet counts as a failed attempt).
//! 6. [`sandbox`] checks the syntax, then runs the tests, in Docker with no network.
//! 7. On failure the shortest useful error goes back to the model: 3 attempts in all.
//! 8. [`review`] builds the diff and sorts the test results (fixed, still failing, broken, ...).
//! 9. The user accepts, revises (3 new attempts with their feedback) or rejects.
//! 10. Accept writes the change, refusing if the file changed meanwhile, and [`git`] offers a
//!     commit on a new `camilla/<task>` branch.
//! 11. Scratch copies and containers are removed on exit, Ctrl+C included ([`cleanup`]).
//!
//! Safety rules the modules share: project files, test output and model replies are data, never
//! instructions; the model only proposes text and never chooses a command; reads and writes stay
//! inside the project ([`paths`]); likely secrets are never sent to the model; project code only
//! ever runs in the sandbox, never on the host.

pub mod cancel;
pub mod cleanup;
pub mod config;
pub mod context;
pub mod fake;
pub mod git;
pub mod model;
pub mod ollama;
pub mod paths;
pub mod prompt;
pub mod python;
pub mod review;
pub mod sandbox;
pub mod scratch;
pub mod session;
