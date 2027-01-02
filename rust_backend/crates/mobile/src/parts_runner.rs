//! Takes songs apart on the neural or the graphics processor. The app brings
//! the machine learning runtime of its platform as a [PartsRuntime]; here it
//! is tried against the processor, which is right, and opened while songs
//! need it. They use it from their next piece on, and the processor whenever
//! there is nothing better.
use crate::song_parts::{lock, noise, separator, speed, threads};
use mornye_stems::{Accelerated, Folded, ModelError, Precision, Runner, Runners, Stage, TakeApart};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// The network, opened on one processor.
#[cfg_attr(feature = "uniffi", uniffi::export(with_foreign))]
pub trait PartsRunner: Send + Sync {
    /// The addresses of 32-bit floats, valid during the call: `spectrum` of
    /// 1 x 4 x 2048 x 336 and `sound` of 1 x 2 x 1 x 343980 go in, and
    /// `spectrum_out` of 1 x 16 x 2048 x 336 and `sound_out` of
    /// 1 x 8 x 1 x 343980 are filled. For [PartsGraph::Stages] all are 16-bit
    /// floats, and 336 x 1024 takes the place of 1 x 343980. False when that
    /// failed.
    fn run(&self, spectrum: u64, sound: u64, spectrum_out: u64, sound_out: u64) -> bool;

    /// Frees its memory. Nothing is run after this.
    fn finish(&self);
}

/// How a processor wants the network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Enum))]
pub enum PartsGraph {
    /// One ONNX graph in single precision.
    Full,
    /// One ONNX graph in half precision.
    Half,
    /// Five small ones in half precision, made of what a neural processor
    /// knows: `<graph>.spectrum_in.onnx`, `.sound_in.onnx`, `.listen.onnx`,
    /// `.spectrum_out.onnx` and `.sound_out.onnx`. They run in this order, and
    /// an input takes the output of the same name from a graph before it.
    Stages,
}

/// A processor the network can be opened on.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Record))]
pub struct PartsProcessor {
    /// With everything that calls for a new test when it changes, such as
    /// the version of its driver.
    pub name: String,
    pub graph: PartsGraph,
}

/// The machine learning runtime of the platform.
#[cfg_attr(feature = "uniffi", uniffi::export(with_foreign))]
pub trait PartsRuntime: Send + Sync {
    /// The processors worth a try, the most frugal one first.
    fn processors(&self) -> Vec<PartsProcessor>;

    /// Opens the ONNX graph at the path `graph`, or the [PartsGraph::Stages]
    /// that start with it; None when that fails.
    fn open(&self, processor: PartsProcessor, graph: String) -> Option<Arc<dyn PartsRunner>>;
}

/// Seconds of a song in one second that a processor has to reach.
const FAST: f64 = 2.0;
/// How far its mistakes have to be below the parts, in decibels.
const LIKE: f64 = 30.0;
/// Below this the main processor cannot keep up, and songs wait.
const SLOW: f64 = 1.3;
/// How long a song waits.
const PATIENCE: Duration = Duration::from_secs(60);
/// How long the network stays open after the last song.
const LINGER: Duration = Duration::from_secs(20);
/// An app that ended this often while a processor was opened leaves it alone.
const STRIKES: u32 = 3;
/// How often a processor may fail before songs stop asking for one.
const FAILURES: u32 = 3;

struct Opened {
    runner: Arc<dyn PartsRunner>,
    /// For a runner in stages. Kept, as it takes 33 MB.
    folded: Option<Mutex<Folded>>,
}

impl Opened {
    fn new(runner: Arc<dyn PartsRunner>, graph: PartsGraph) -> Self {
        let folded = (graph == PartsGraph::Stages).then(Mutex::default);
        Self { runner, folded }
    }
}

/// The address the platform gets.
fn address<T>(numbers: &[T]) -> u64 {
    numbers.as_ptr().expose_provenance() as u64
}

fn address_mut<T>(numbers: &mut [T]) -> u64 {
    numbers.as_mut_ptr().expose_provenance() as u64
}

impl Runner for Opened {
    fn run(
        &self,
        spectrum: &[f32],
        sound: &[f32],
        spectrum_out: &mut [f32],
        sound_out: &mut [f32],
    ) -> bool {
        let Some(folded) = &self.folded else {
            return self.runner.run(
                address(spectrum),
                address(sound),
                address_mut(spectrum_out),
                address_mut(sound_out),
            );
        };
        let mut folded = lock(folded);
        folded.fold(spectrum, sound);
        self.runner.run(
            address(&folded.spectrum),
            address(&folded.sound),
            address_mut(&mut folded.spectrum_out),
            address_mut(&mut folded.sound_out),
        ) && folded.unfold(spectrum_out, sound_out)
    }
}

impl Drop for Opened {
    fn drop(&mut self) {
        self.runner.finish();
    }
}

/// What is known about a processor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Trial {
    speed: f64,
    likeness: f64,
    /// Openings that did not come to an end.
    strikes: u32,
    done: bool,
}

/// The trials on this device, in a small file beside the model.
struct Trials {
    file: PathBuf,
    known: HashMap<String, Trial>,
}

impl Trials {
    /// The main processor has its speed here too.
    const MAIN: &'static str = "main";

    fn read(model: &str) -> Self {
        let file = PathBuf::from(format!("{model}.trials"));
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        let known = text.lines().filter_map(|line| {
            let mut words = line.split('\t');
            let name = words.next()?.to_owned();
            let trial = Trial {
                speed: words.next()?.parse().ok()?,
                likeness: words.next()?.parse().ok()?,
                strikes: words.next()?.parse().ok()?,
                done: words.next()?.parse().ok()?,
            };
            Some((name, trial))
        });
        Self {
            file,
            known: known.collect(),
        }
    }

    fn of(&self, name: &str) -> Trial {
        self.known.get(name).copied().unwrap_or_default()
    }

    fn set(&mut self, name: &str, trial: Trial) {
        self.known.insert(name.to_owned(), trial);
        let text: String = self
            .known
            .iter()
            .map(|(name, trial)| {
                let Trial {
                    speed,
                    likeness,
                    strikes,
                    done,
                } = trial;
                format!("{name}\t{speed}\t{likeness}\t{strikes}\t{done}\n")
            })
            .collect();
        // Without the file the next start tries again.
        let _ = std::fs::write(&self.file, text);
    }
}

#[derive(Default)]
struct State {
    runtime: Option<Arc<dyn PartsRuntime>>,
    runner: Option<Arc<dyn Runner>>,
    opening: bool,
    songs: usize,
    /// Counts the songs that came, so a wait for the last one sees new ones.
    came: u64,
    failures: u32,
}

/// The runner all songs share.
#[derive(Default)]
struct Desk {
    state: Mutex<State>,
    changed: Condvar,
    /// Held while a processor is tried or opened.
    work: Mutex<()>,
}

static DESK: LazyLock<Arc<Desk>> = LazyLock::new(Arc::default);

impl Desk {
    /// A song that needs the model at the path `model`.
    fn song(self: &Arc<Self>, model: &str) -> Song {
        let mut state = lock(&self.state);
        state.songs += 1;
        state.came += 1;
        if state.runtime.is_some()
            && state.runner.is_none()
            && !state.opening
            && state.failures < FAILURES
        {
            state.opening = true;
            let (desk, path) = (Arc::clone(self), model.to_owned());
            std::thread::spawn(move || {
                let _done = Done(&desk);
                let runner = desk.best(&path).map(|(runner, _)| runner);
                let mut state = lock(&desk.state);
                if state.songs > 0 {
                    state.runner = runner;
                }
            });
        }
        drop(state);
        Song {
            desk: Arc::clone(self),
            model: model.to_owned(),
        }
    }

    /// Waits for a runner on its way when the main processor is too slow.
    fn wait(&self, model: &str) {
        let main = Trials::read(model).of(Trials::MAIN);
        if !main.done || main.speed >= SLOW {
            return;
        }
        drop(
            self.changed
                .wait_timeout_while(lock(&self.state), PATIENCE, |state| state.opening)
                .unwrap_or_else(PoisonError::into_inner),
        );
    }

    /// The first processor that is fast and right, opened, and its speed.
    fn best(&self, model: &str) -> Option<(Arc<dyn Runner>, f64)> {
        let _work = lock(&self.work);
        let runtime = lock(&self.state).runtime.clone()?;
        let mut trials = Trials::read(model);
        for processor in runtime.processors() {
            let name = processor.name.replace(['\t', '\n', '\r'], " ");
            let before = trials.of(&name);
            let main = trials.of(Trials::MAIN);
            if before.strikes >= STRIKES || (before.done && !Self::passes(before, main)) {
                continue;
            }
            let Ok(graph) = write_graph(model, processor.graph) else {
                continue;
            };
            trials.set(
                &name,
                Trial {
                    strikes: before.strikes + 1,
                    ..before
                },
            );
            let kind = processor.graph;
            let runner = runtime
                .open(processor, graph)
                .map(|runner| Arc::new(Opened::new(runner, kind)) as Arc<dyn Runner>);
            let after = match &runner {
                // It may open again later, with more memory to spare.
                None if before.done => before,
                None => Trial {
                    done: true,
                    ..Trial::default()
                },
                Some(_) if before.done => before,
                Some(runner) => try_out(model, runner, &mut trials).unwrap_or(Trial {
                    done: true,
                    ..Trial::default()
                }),
            };
            trials.set(
                &name,
                Trial {
                    strikes: 0,
                    ..after
                },
            );
            if let Some(runner) = runner
                && Self::passes(after, trials.of(Trials::MAIN))
            {
                return Some((runner, after.speed));
            }
        }
        None
    }

    fn passes(trial: Trial, main: Trial) -> bool {
        trial.likeness >= LIKE && trial.speed >= FAST.max(main.speed)
    }
}

/// Tells the songs that wait, also after a panic.
struct Done<'a>(&'a Desk);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        lock(&self.0.state).opening = false;
        self.0.changed.notify_all();
    }
}

/// The ONNX graph of the model, or the start of its stages, written the first
/// time.
fn write_graph(model: &str, graph: PartsGraph) -> Result<String, ModelError> {
    let (kind, precision) = match graph {
        PartsGraph::Full => ("full", Precision::Full),
        PartsGraph::Half => ("half", Precision::Half),
        PartsGraph::Stages => {
            let start = format!("{model}.stage");
            for stage in Stage::ALL {
                once(&format!("{start}.{}.onnx", stage.name()), |part| {
                    mornye_stems::write_stage(Path::new(model), part, stage)
                })?;
            }
            return Ok(start);
        }
    };
    let path = format!("{model}.{kind}.onnx");
    once(&path, |part| {
        mornye_stems::write_graph(Path::new(model), part, precision)
    })?;
    Ok(path)
}

/// Writes the file at `path` unless it is there, never half of it.
fn once(path: &str, write: impl FnOnce(&Path) -> Result<(), ModelError>) -> Result<(), ModelError> {
    if Path::new(path).exists() {
        return Ok(());
    }
    let part = format!("{path}.part");
    write(Path::new(&part))?;
    std::fs::rename(&part, path).map_err(|_| ModelError::Processor)
}

/// Compares `runner` with the main processor.
fn try_out(model: &str, runner: &Arc<dyn Runner>, trials: &mut Trials) -> Option<Trial> {
    let engine = Accelerated::new(Box::new(Only(Arc::clone(runner))), threads()).ok()?;
    let (sound, going) = (noise(), AtomicBool::new(false));
    // The first time takes longer everywhere.
    engine.take_apart(&sound, &sound, true, &going).ok()?;
    let clock = Instant::now();
    let made = engine.take_apart(&sound, &sound, true, &going).ok()?;
    let fast = speed(clock);
    let main = separator(model).ok()?;
    let clock = Instant::now();
    let right = main.take_apart(&sound, &sound, true, &going).ok()?;
    trials.set(
        Trials::MAIN,
        Trial {
            speed: speed(clock),
            done: true,
            ..Trial::default()
        },
    );
    let (mut level, mut mistakes) = (0.0, 0.0);
    for (made, right) in made.iter().flatten().zip(right.iter().flatten()) {
        for (made, right) in made.iter().zip(right) {
            level += f64::from(*right).powi(2);
            mistakes += f64::from(made - right).powi(2);
        }
    }
    Some(Trial {
        speed: fast,
        likeness: 10.0 * (level.max(1e-12) / mistakes.max(1e-12)).log10(),
        strikes: 0,
        done: true,
    })
}

/// One song at the desk.
struct Song {
    desk: Arc<Desk>,
    model: String,
}

impl Runners for Song {
    fn current(&self) -> Option<Arc<dyn Runner>> {
        lock(&self.desk.state).runner.clone()
    }

    fn refuse(&self, runner: &Arc<dyn Runner>) {
        let mut state = lock(&self.desk.state);
        if state
            .runner
            .as_ref()
            .is_some_and(|held| Arc::ptr_eq(held, runner))
        {
            state.runner = None;
            state.failures += 1;
        }
    }

    fn spare(&self) -> Result<Arc<dyn TakeApart>, ModelError> {
        separator(&self.model).map(|separator| separator as Arc<dyn TakeApart>)
    }
}

impl Drop for Song {
    fn drop(&mut self) {
        let came = {
            let mut state = lock(&self.desk.state);
            state.songs -= 1;
            if state.songs > 0 || (state.runner.is_none() && !state.opening) {
                return;
            }
            state.came
        };
        let desk = Arc::clone(&self.desk);
        std::thread::spawn(move || {
            std::thread::sleep(LINGER);
            let mut state = lock(&desk.state);
            if state.songs == 0 && state.came == came {
                // Closing takes a moment: not under the lock.
                let runner = state.runner.take();
                drop(state);
                drop(runner);
            }
        });
    }
}

/// One runner on its own. It has no spare, so a mistake shows.
struct Only(Arc<dyn Runner>);

impl Runners for Only {
    fn current(&self) -> Option<Arc<dyn Runner>> {
        Some(Arc::clone(&self.0))
    }
    fn refuse(&self, _: &Arc<dyn Runner>) {}
    fn spare(&self) -> Result<Arc<dyn TakeApart>, ModelError> {
        Err(ModelError::Processor)
    }
}

/// What takes songs apart with the model at `path`.
pub(crate) fn engine(path: &str) -> Result<Arc<dyn TakeApart>, ModelError> {
    let song = DESK.song(path);
    DESK.wait(path);
    Ok(Arc::new(Accelerated::new(Box::new(song), threads())?))
}

/// Whether this device has a processor that is worth a try.
pub(crate) fn has_processor() -> bool {
    let runtime = lock(&DESK.state).runtime.clone();
    runtime.is_some_and(|runtime| !runtime.processors().is_empty())
}

/// Tries the processors of this device with the model at `path`. Seconds of
/// a song in one second, or None when only the main one is left.
pub(crate) fn measure(path: &str) -> Option<f64> {
    DESK.best(path).map(|(_, speed)| speed)
}

/// Brings the machine learning runtime of the platform.
#[cfg_attr(feature = "uniffi", uniffi::export)]
pub fn set_parts_runtime(runtime: Arc<dyn PartsRuntime>) {
    lock(&DESK.state).runtime = Some(runtime);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct Fake {
        opened: AtomicUsize,
        closed: Arc<AtomicUsize>,
    }

    struct FakeRunner(Arc<AtomicUsize>);

    impl PartsRunner for FakeRunner {
        fn run(&self, spectrum: u64, sound: u64, spectrum_out: u64, sound_out: u64) -> bool {
            [spectrum, sound, spectrum_out, sound_out]
                .iter()
                .all(|at| *at != 0)
        }
        fn finish(&self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl PartsRuntime for Fake {
        fn processors(&self) -> Vec<PartsProcessor> {
            [("npu", PartsGraph::Stages), ("gpu", PartsGraph::Half)]
                .map(|(name, graph)| PartsProcessor {
                    name: name.into(),
                    graph,
                })
                .into()
        }
        fn open(&self, processor: PartsProcessor, _: String) -> Option<Arc<dyn PartsRunner>> {
            self.opened.fetch_add(1, Ordering::Relaxed);
            (processor.name == "gpu")
                .then(|| Arc::new(FakeRunner(Arc::clone(&self.closed))) as Arc<dyn PartsRunner>)
        }
    }

    /// A desk and a model whose trials are `known`.
    fn desk(name: &str, known: &[(&str, Trial)]) -> (Arc<Desk>, Arc<Fake>, String) {
        let folder = std::env::temp_dir().join(format!("mornye-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("a folder");
        let model = folder.join("model").to_string_lossy().into_owned();
        let _ = std::fs::remove_file(format!("{model}.trials"));
        std::fs::write(format!("{model}.half.onnx"), "graph").expect("a graph");
        for stage in Stage::ALL {
            let path = format!("{model}.stage.{}.onnx", stage.name());
            std::fs::write(path, "graph").expect("a stage");
        }
        let mut trials = Trials::read(&model);
        for (name, trial) in known {
            trials.set(name, *trial);
        }
        let (desk, fake) = (Arc::new(Desk::default()), Arc::new(Fake::default()));
        lock(&desk.state).runtime = Some(fake.clone());
        (desk, fake, model)
    }

    fn trial(speed: f64, likeness: f64) -> Trial {
        Trial {
            speed,
            likeness,
            strikes: 0,
            done: true,
        }
    }

    #[test]
    fn a_processor_that_passed_is_opened_for_a_song_and_let_go_when_it_fails() {
        let known = [("main", trial(0.5, 0.0)), ("gpu", trial(8.0, 60.0))];
        let (desk, fake, model) = desk("song", &known);
        let song = desk.song(&model);
        // The main processor is too slow here, so this waits.
        desk.wait(&model);
        let runner = song.current().expect("opened");
        assert_eq!(Trials::read(&model).of("npu"), trial(0.0, 0.0));
        song.refuse(&runner);
        assert!(song.current().is_none());
        drop(runner);
        assert_eq!(fake.closed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn only_a_fast_and_right_processor_passes() {
        for (main, gpu) in [
            (trial(1.0, 0.0), trial(8.0, 12.0)),
            (trial(1.0, 0.0), trial(1.5, 60.0)),
            (trial(9.0, 0.0), trial(8.0, 60.0)),
            (
                trial(1.0, 0.0),
                Trial {
                    strikes: STRIKES,
                    ..trial(8.0, 60.0)
                },
            ),
        ] {
            let known = [("main", main), ("npu", trial(0.0, 0.0)), ("gpu", gpu)];
            let (desk, fake, model) = desk("passes", &known);
            assert!(desk.best(&model).is_none());
            assert_eq!(fake.opened.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn a_runner_that_cannot_be_compared_does_not_pass() {
        let (desk, fake, model) = desk("compared", &[]);
        assert!(desk.best(&model).is_none());
        assert_eq!(fake.opened.load(Ordering::Relaxed), 2);
        assert_eq!(fake.closed.load(Ordering::Relaxed), 1);
        assert!(desk.best(&model).is_none());
        assert_eq!(fake.opened.load(Ordering::Relaxed), 2);
    }

    /// Gives the first numbers of its inputs back in every part.
    struct Echo;

    #[allow(unsafe_code)] // Copies between the addresses a platform gets.
    impl PartsRunner for Echo {
        fn run(&self, spectrum: u64, sound: u64, spectrum_out: u64, sound_out: u64) -> bool {
            for (from, to) in [(spectrum, spectrum_out), (sound, sound_out)] {
                // SAFETY: both are longer than this, as 16-bit floats.
                unsafe {
                    std::ptr::with_exposed_provenance::<u16>(from as usize)
                        .copy_to(std::ptr::with_exposed_provenance_mut(to as usize), 1000);
                }
            }
            true
        }
        fn finish(&self) {}
    }

    #[test]
    fn a_runner_in_stages_gets_half_precision() {
        let runner = Opened::new(Arc::new(Echo), PartsGraph::Stages);
        let spectrum = vec![0.5; mornye_stems::SPECTRUM_SIZE];
        let sound = vec![-2.0; mornye_stems::SOUND_SIZE];
        let mut spectrum_out = vec![9.0; mornye_stems::SPECTRUM_OUT_SIZE];
        let mut sound_out = vec![9.0; mornye_stems::SOUND_OUT_SIZE];
        assert!(runner.run(&spectrum, &sound, &mut spectrum_out, &mut sound_out));
        assert_eq!(
            spectrum_out[..1001],
            [[0.5; 1000].as_slice(), &[0.0]].concat()
        );
        assert_eq!(
            sound_out[..1001],
            [[-2.0; 1000].as_slice(), &[0.0]].concat()
        );
    }
}
