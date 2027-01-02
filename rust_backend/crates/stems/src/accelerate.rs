//! Runs the network somewhere else than on the processor: the graph of
//! [crate::onnx] on the graphics or the neural processor. Everything around
//! the graph, the spectrum and the levels, stays here.

use crate::fourier::{self, BINS};
use crate::network::{FRAMES, Level, PARTS, SEGMENT, SOURCES};
use crate::pool::Pool;
use crate::{CALM, ModelError, Sources, Stopped, TakeApart, is_whole};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// How many numbers go into the graph and come out of it.
pub const SPECTRUM_SIZE: usize = PARTS * BINS * FRAMES;
pub const SOUND_SIZE: usize = 2 * SEGMENT;
pub const SPECTRUM_OUT_SIZE: usize = SOURCES * SPECTRUM_SIZE;
pub const SOUND_OUT_SIZE: usize = SOURCES * SOUND_SIZE;

/// Something that runs the graph.
pub trait Runner: Send + Sync {
    /// Fills `spectrum_out` and `sound_out`. False when it could not.
    fn run(
        &self,
        spectrum: &[f32],
        sound: &[f32],
        spectrum_out: &mut [f32],
        sound_out: &mut [f32],
    ) -> bool;
}

/// Where a [Runner] comes from. It may turn up or go while a song plays.
pub trait Runners: Send + Sync {
    fn current(&self) -> Option<Arc<dyn Runner>>;

    /// `runner` could not do its work, or did it wrong.
    fn refuse(&self, runner: &Arc<dyn Runner>);

    /// The network on the processor, for as long as there is no runner.
    fn spare(&self) -> Result<Arc<dyn TakeApart>, ModelError>;
}

/// The network on a [Runner] while there is one, else on the processor.
pub struct Accelerated {
    runners: Box<dyn Runners>,
    pool: Mutex<Pool>,
    /// Held only while it is needed, because it takes the memory of a model.
    spare: Mutex<Option<Arc<dyn TakeApart>>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Accelerated {
    /// Fails without a runner when the model cannot be used.
    pub fn new(runners: Box<dyn Runners>, threads: usize) -> Result<Self, ModelError> {
        let spare = match runners.current() {
            Some(_) => None,
            None => Some(runners.spare()?),
        };
        Ok(Self {
            runners,
            pool: Mutex::new(Pool::new(threads)?),
            spare: Mutex::new(spare),
        })
    }

    fn run(runner: &dyn Runner, pool: &mut Pool, left: &[f32], right: &[f32]) -> Option<Sources> {
        assert!(left.len() == SEGMENT && right.len() == SEGMENT);
        let rows = fourier::spectrum(pool, left, right);
        let row_level = Level::of(&[&rows]);
        // From `[row][part][frame]` to `[part][row][frame]`.
        let mut spectrum = vec![0.0; SPECTRUM_SIZE];
        pool.chunks(&mut spectrum, FRAMES, |(), at, out| {
            let (part, row) = (at / BINS, at % BINS);
            let from = &rows[(row * PARTS + part) * FRAMES..];
            for (out, value) in out.iter_mut().zip(from) {
                *out = row_level.even(*value);
            }
        });
        let level = Level::of(&[left, right]);
        let sound: Vec<f32> = left
            .iter()
            .chain(right)
            .map(|value| level.even(*value))
            .collect();

        let mut made = vec![0.0; SPECTRUM_OUT_SIZE];
        let mut sound_made = vec![0.0; SOUND_OUT_SIZE];
        if !runner.run(&spectrum, &sound, &mut made, &mut sound_made) {
            return None;
        }

        let parts = SOURCES * PARTS;
        let mut rows = vec![0.0; SPECTRUM_OUT_SIZE];
        pool.chunks(&mut rows, FRAMES, |(), at, out| {
            let (row, part) = (at / parts, at % parts);
            let from = &made[(part * BINS + row) * FRAMES..];
            for (out, value) in out.iter_mut().zip(from) {
                *out = row_level.back(*value);
            }
        });
        let sources: Sources = std::array::from_fn(|source| {
            let mut out: [Vec<f32>; 2] = std::array::from_fn(|side| {
                let start = (source * 2 + side) * SEGMENT;
                let from = &sound_made[start..start + SEGMENT];
                from.iter().map(|value| level.back(*value)).collect()
            });
            let [left, right] = &mut out;
            fourier::add_sound(pool, &rows, SOURCES, source, left, right);
            out
        });
        let whole = sources.iter().flatten().all(|side| is_whole(side));
        whole.then_some(sources)
    }
}

impl TakeApart for Accelerated {
    fn take_apart(
        &self,
        left: &[f32],
        right: &[f32],
        hurry: bool,
        stop: &AtomicBool,
    ) -> Result<Sources, Stopped> {
        if let Some(runner) = self.runners.current() {
            let mut pool = lock(&self.pool);
            if stop.load(Ordering::Relaxed) {
                return Err(Stopped);
            }
            pool.width = if hurry { pool.threads() } else { CALM };
            if let Some(sources) = Self::run(&*runner, &mut pool, left, right) {
                *lock(&self.spare) = None;
                return Ok(sources);
            }
            self.runners.refuse(&runner);
        }
        let spare = {
            let mut spare = lock(&self.spare);
            match &*spare {
                Some(spare) => Arc::clone(spare),
                None => {
                    let opened = self.runners.spare().map_err(|_| Stopped)?;
                    Arc::clone(spare.insert(opened))
                }
            }
        };
        spare.take_apart(left, right, hurry, stop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// Hands back silence, or fails.
    struct Silent(bool);

    impl Runner for Silent {
        fn run(&self, spectrum: &[f32], sound: &[f32], _: &mut [f32], _: &mut [f32]) -> bool {
            assert_eq!((spectrum.len(), sound.len()), (SPECTRUM_SIZE, SOUND_SIZE));
            self.0
        }
    }

    /// Every part is the song itself.
    struct Whole;

    impl TakeApart for Whole {
        fn take_apart(
            &self,
            left: &[f32],
            right: &[f32],
            _: bool,
            _: &AtomicBool,
        ) -> Result<Sources, Stopped> {
            Ok(std::array::from_fn(|_| [left.to_vec(), right.to_vec()]))
        }
    }

    #[derive(Default)]
    struct Desk {
        runner: Mutex<Option<Arc<dyn Runner>>>,
        spares: AtomicUsize,
    }

    impl Runners for Arc<Desk> {
        fn current(&self) -> Option<Arc<dyn Runner>> {
            lock(&self.runner).clone()
        }
        fn refuse(&self, _: &Arc<dyn Runner>) {
            *lock(&self.runner) = None;
        }
        fn spare(&self) -> Result<Arc<dyn TakeApart>, ModelError> {
            self.spares.fetch_add(1, Ordering::Relaxed);
            Ok(Arc::new(Whole))
        }
    }

    #[test]
    fn the_processor_works_until_a_runner_comes_and_after_it_fails() {
        let desk = Arc::new(Desk::default());
        let engine = Accelerated::new(Box::new(Arc::clone(&desk)), 2).expect("opened");
        // A wave that is the same on both sides is worth its own average.
        let side: Vec<f32> = (0..SEGMENT).map(|at| (at as f32 * 0.05).sin()).collect();
        let take = || {
            let sources = engine
                .take_apart(&side, &side, true, &AtomicBool::new(false))
                .expect("taken apart");
            sources[0][0][SEGMENT / 2..][..100].to_vec()
        };
        let whole = side[SEGMENT / 2..][..100].to_vec();
        assert_eq!(take(), whole);

        *lock(&desk.runner) = Some(Arc::new(Silent(true)));
        assert!(take().iter().all(|value| value.abs() < 1e-2));
        assert!(lock(&engine.spare).is_none());

        *lock(&desk.runner) = Some(Arc::new(Silent(false)));
        assert_eq!(take(), whole);
        assert!(lock(&desk.runner).is_none());
        assert_eq!(desk.spares.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_stopped_song_asks_no_runner() {
        let desk = Arc::new(Desk::default());
        *lock(&desk.runner) = Some(Arc::new(Silent(true)));
        let engine = Accelerated::new(Box::new(desk), 1).expect("opened");
        let side = vec![0.0; SEGMENT];
        let taken = engine.take_apart(&side, &side, false, &AtomicBool::new(true));
        assert!(taken.is_err());
    }
}
