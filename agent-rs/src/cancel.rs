//! Cancellation: one flag that every long step checks, plus a wake-up for the async model request.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Notify;

/// Set once, never cleared: after a cancel the session winds down.
#[derive(Default)]
pub struct Cancel {
    flag: AtomicBool,
    notify: Notify,
}

impl Cancel {
    /// A new, not-canceled flag, shareable between threads.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Cancel: sets the flag and wakes anything waiting in [`Cancel::cancelled`].
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// True once [`Cancel::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// Resolves when canceled (immediately if it already was). Used to abort a model request.
    pub async fn cancelled(&self) {
        loop {
            let waiter = self.notify.notified(); // register before checking, so a cancel can't slip between
            if self.is_cancelled() {
                return;
            }
            waiter.await;
        }
    }
}
