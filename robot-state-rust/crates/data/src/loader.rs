//! An epoch's batches, made ahead of time on several cores.

use crate::{Batch, Clips, Error};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;

/// Gives the batches in order; stops early if it is dropped. An error ends it.
pub struct Loader {
    ready: Option<mpsc::Receiver<Result<Batch, Error>>>,
    maker: Option<JoinHandle<()>>,
}

impl Loader {
    /// `order`: the clips of each batch, from [`Clips::batches`].
    /// `threads` work on one batch together; `ahead` finished batches wait, about 2 MB a picture.
    pub fn new(
        clips: Arc<Clips>,
        epoch: u64,
        order: Vec<Vec<usize>>,
        threads: usize,
        ahead: usize,
    ) -> Result<Self, Error> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("data-{i}"))
            .build()?;
        let (send, ready) = mpsc::sync_channel(ahead.saturating_sub(1));
        let maker = std::thread::Builder::new()
            .name("data".into())
            .spawn(move || {
                for some in &order {
                    let made = pool.install(|| clips.batch(epoch, some));
                    let failed = made.is_err();
                    if send.send(made).is_err() || failed {
                        return;
                    }
                }
            })?;
        Ok(Self {
            ready: Some(ready),
            maker: Some(maker),
        })
    }
}

impl Iterator for Loader {
    type Item = Result<Batch, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Ok(b) = self.ready.as_ref()?.recv() {
            return Some(b);
        }
        self.ready = None;
        match self.maker.take()?.join() {
            Ok(()) => None,
            Err(_) => Some(Err("the data thread panicked".into())),
        }
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.ready = None;
        if let Some(m) = self.maker.take() {
            let _ = m.join();
        }
    }
}
