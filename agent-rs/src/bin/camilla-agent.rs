//! `camilla-agent`: type a task, review the tested diff, accept / revise / reject.
//!
//! camilla-agent [--project DIR] [--model NAME] [--ollama-url URL] [--prompt-style raw|chat]
//!               [--test-cmd CMD] [--task TEXT] [--setup-sandbox] [--help]

use camilla_agent::cancel::Cancel;
use camilla_agent::cleanup;
use camilla_agent::config::{normalize_url, Config, PromptStyle};
use camilla_agent::model::Model;
use camilla_agent::ollama::OllamaModel;
use camilla_agent::review::{self, Review};
use camilla_agent::sandbox::{self, DockerSandbox, Sandbox};
use camilla_agent::session::{Agent, Decision, Frontend, Outcome};
use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;

const USAGE: &str = "camilla-agent: fixes a bug in a Python project, tests the fix in a sandbox, and shows you the diff.

Usage: camilla-agent [options]

  --project DIR        the project to work on (default: the current folder)
  --model NAME         Ollama model (default: camilla; env CAMILLA_MODEL)
  --ollama-url URL     Ollama address (default: http://localhost:11434; env OLLAMA_HOST)
  --prompt-style S     raw (Camilla's training format) or chat (default: raw for camilla*, else chat)
  --test-cmd CMD       test command run in the sandbox (default: python -m pytest ...)
  --task TEXT          do this one task and exit, instead of asking for tasks
  --setup-sandbox      build the sandbox image (needs Docker and internet, once), then exit
  --help               this text

The project's .camilla.toml may set model, prompt_style, temperature, repeat_penalty, num_ctx,
num_predict, test_command and test_timeout_secs. Your files change only when you accept a change.";

struct Args {
    project: PathBuf,
    model: Option<String>,
    ollama_url: Option<String>,
    prompt_style: Option<PromptStyle>,
    test_cmd: Option<String>,
    task: Option<String>,
    setup_sandbox: bool,
}

fn parse_args() -> Result<Option<Args>, String> {
    let mut a = Args {
        project: PathBuf::from("."),
        model: None,
        ollama_url: None,
        prompt_style: None,
        test_cmd: None,
        task: None,
        setup_sandbox: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match flag.as_str() {
            "--help" | "-h" => return Ok(None),
            "--project" => a.project = PathBuf::from(value("--project")?),
            "--model" => a.model = Some(value("--model")?),
            "--ollama-url" => a.ollama_url = Some(value("--ollama-url")?),
            "--prompt-style" => {
                a.prompt_style = Some(PromptStyle::parse(&value("--prompt-style")?)?)
            }
            "--test-cmd" => a.test_cmd = Some(value("--test-cmd")?),
            "--task" => a.task = Some(value("--task")?),
            "--setup-sandbox" => a.setup_sandbox = true,
            other => return Err(format!("unknown option {other} (see --help)")),
        }
    }
    Ok(Some(a))
}

/// The terminal front end.
struct Terminal {
    color: bool,
}

impl Terminal {
    fn ask(&mut self, prompt: &str) -> Option<String> {
        print!("{prompt}");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        match std::io::stdin().lock().read_line(&mut line) {
            Ok(0) | Err(_) => None, // end of input
            Ok(_) => Some(line.trim().to_string()),
        }
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }
}

impl Frontend for Terminal {
    fn info(&mut self, msg: &str) {
        println!("{}", self.paint("2", msg));
    }

    fn review(&mut self, r: &Review) -> Decision {
        println!();
        let changed = if r.changed.is_empty() {
            String::new()
        } else {
            format!(" ({})", r.changed.join(", "))
        };
        println!(
            "{}",
            self.paint("1", &format!("Change to {}{changed}", r.file.display()))
        );
        println!(
            "{}",
            if self.color {
                review::colorize(&r.diff)
            } else {
                r.diff.clone()
            }
        );
        if let Some(c) = &r.comparison {
            let list = |v: &Vec<String>| v.join(", ");
            if !c.fixed.is_empty() {
                println!(
                    "{}",
                    self.paint("32", &format!("  fixed: {}", list(&c.fixed)))
                );
            }
            if !c.still_failing.is_empty() {
                println!(
                    "{}",
                    self.paint(
                        "33",
                        &format!("  still failing: {}", list(&c.still_failing))
                    )
                );
            }
            if !c.broken.is_empty() {
                println!(
                    "{}",
                    self.paint(
                        "31",
                        &format!("  BROKEN (passed before): {}", list(&c.broken))
                    )
                );
            }
            if !c.new_failing.is_empty() {
                println!(
                    "{}",
                    self.paint("31", &format!("  failing (new): {}", list(&c.new_failing)))
                );
            }
            println!("  {} other tests still pass", c.passing.len());
        }
        let code = if r.verdict.is_success() {
            "32;1"
        } else {
            "33;1"
        };
        println!("{}", self.paint(code, &r.verdict.describe()));
        if let review::Verdict::SyntaxError(e) = &r.verdict {
            println!("{e}");
        }
        if !r.explanation.is_empty() {
            println!(
                "{}",
                self.paint("2", &format!("{}'s explanation (not checked):", r.model))
            );
            println!("{}", r.explanation);
        }
        loop {
            match self
                .ask("\n[a]ccept, [r]evise, or [x] reject? ")
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                None | Some("x" | "reject" | "n" | "no") => return Decision::Reject,
                Some("a" | "accept" | "y" | "yes") => return Decision::Accept,
                Some("r" | "revise") => match self.ask("What should change? ") {
                    Some(fb) if !fb.is_empty() => return Decision::Revise(fb),
                    _ => continue,
                },
                _ => println!("Type a, r or x."),
            }
        }
    }

    fn confirm(&mut self, question: &str) -> bool {
        matches!(
            self.ask(&format!("{question} [y/N] "))
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("y" | "yes")
        )
    }
}

fn main() {
    std::process::exit(run());
}

fn run() -> i32 {
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => {
            println!("{USAGE}");
            return 0;
        }
        Err(e) => {
            eprintln!("camilla-agent: {e}");
            return 2;
        }
    };
    let mut cfg = Config::default();
    let Ok(root) = args.project.canonicalize() else {
        eprintln!(
            "camilla-agent: can't open the project folder {}",
            args.project.display()
        );
        return 2;
    };
    if let Err(e) = cfg.apply_project_file(&root) {
        eprintln!("camilla-agent: {e}");
        return 2;
    }
    cfg.apply_env();
    if let Some(m) = args.model {
        cfg.model = m;
    }
    if let Some(u) = args.ollama_url {
        cfg.ollama_url = normalize_url(&u);
    }
    if let Some(s) = args.prompt_style {
        cfg.prompt_style = Some(s);
    }
    if let Some(t) = args.test_cmd {
        cfg.test_command = t;
    }

    if args.setup_sandbox {
        println!("Building the sandbox image {} ...", cfg.sandbox_image);
        return match sandbox::setup_image(&cfg.sandbox_image) {
            Ok(()) => {
                println!("Done.");
                0
            }
            Err(e) => {
                eprintln!("camilla-agent: {e}");
                1
            }
        };
    }

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("camilla-agent: {e}");
            return 1;
        }
    };
    let cancel = Cancel::new();
    // Ctrl+C: stop the model request, kill the test containers, delete the scratch copy, exit 130.
    let on_ctrl_c = cancel.clone();
    rt.spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            on_ctrl_c.cancel();
            cleanup::run();
            eprintln!(
                "\nStopped. The scratch copy and test containers are removed. Your project only \
                       changed if you had already accepted a change."
            );
            std::process::exit(130);
        }
    });

    let model = match OllamaModel::new(&cfg, rt.handle().clone()) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("camilla-agent: {e}");
            return 1;
        }
    };
    if let Err(e) = model.check() {
        eprintln!("camilla-agent: {e}");
        return 1;
    }
    let sandbox = DockerSandbox::new(&cfg.sandbox_image);
    if let Err(why) = sandbox.available() {
        println!("Note: {why}. Changes will be shown UNTESTED (nothing runs on your machine).");
    }
    let agent = match Agent::new(&cfg, &root, &model, &sandbox, cancel) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("camilla-agent: {e}");
            return 2;
        }
    };
    let mut ui = Terminal {
        color: std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
    };
    println!(
        "camilla-agent: project {}, model {} ({:?} prompts).",
        root.display(),
        model.name(),
        cfg.style()
    );

    let report = |outcome: Outcome| -> i32 {
        match outcome {
            Outcome::Applied {
                file,
                branch: Some(b),
            } => {
                println!("Done: {} changed and committed on {b}.", file.display());
                0
            }
            Outcome::Applied { file, branch: None } => {
                println!("Done: {} changed (not committed).", file.display());
                0
            }
            Outcome::Rejected => {
                println!("Rejected. Your project is unchanged.");
                0
            }
            Outcome::Cancelled => {
                println!("Cancelled. Your project is unchanged.");
                130
            }
            Outcome::Failed(why) => {
                println!("{why}");
                1
            }
        }
    };
    if let Some(task) = args.task {
        return report(agent.run_task(&task, &mut ui));
    }
    loop {
        let Some(task) = ui.ask("\nTask (empty line to quit): ") else {
            return 0;
        };
        if task.is_empty() {
            return 0;
        }
        report(agent.run_task(&task, &mut ui));
    }
}
