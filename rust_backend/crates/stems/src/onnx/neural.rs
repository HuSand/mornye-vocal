//! The same network for a neural processor, cut into stages.
//!
//! Such a processor works on pictures that fit its own small memory, and its
//! compiler gives up on a row of 86,000 steps. So the sound is folded: 336
//! rows of 1,024 steps, like lines of a text. Before every convolution each
//! row gets the steps next to it from the rows before and after, which makes
//! the result the same as for the long row. Attention goes head by head.

use super::{
    Branch, EPSILON, FLOAT16, Graph, Int, Ints, PIECE, Precision, Steps, Value, field, narrow,
    pitch, store,
};
use crate::accelerate::{SPECTRUM_OUT_SIZE, SPECTRUM_SIZE};
use crate::fourier::BINS;
use crate::math::widen;
use crate::network::{
    CHANNELS, DEPTH, FRAMES, HEAD, HEADS, HIDDEN, KERNEL, LAYERS, LOW_ROWS, PAD, PARTS, SEGMENT,
    SOURCES, STRIDE, WIDTH, check, sound_places, spectrum_places,
};
use crate::weights::{ModelError, Weights};
use std::path::Path;

/// The steps of the sound in a row, and how many rows there are.
const FOLD: usize = 1024;
const FOLDS: usize = FRAMES;
/// A channel of the folded sound. Silence fills the last row.
const FOLDED: usize = FOLDS * FOLD;

/// A part of the network that is compiled and run by itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    SpectrumIn,
    SoundIn,
    Listen,
    SpectrumOut,
    SoundOut,
}

impl Stage {
    /// In the order they run.
    pub const ALL: [Self; 5] = [
        Self::SpectrumIn,
        Self::SoundIn,
        Self::Listen,
        Self::SpectrumOut,
        Self::SoundOut,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::SpectrumIn => "spectrum_in",
            Self::SoundIn => "sound_in",
            Self::Listen => "listen",
            Self::SpectrumOut => "spectrum_out",
            Self::SoundOut => "sound_out",
        }
    }
}

/// One piece as the stages take and give it: in half precision, and the sound
/// of a channel in rows.
pub struct Folded {
    pub spectrum: Vec<u16>,
    pub sound: Vec<u16>,
    pub spectrum_out: Vec<u16>,
    pub sound_out: Vec<u16>,
}

impl Default for Folded {
    fn default() -> Self {
        Self {
            spectrum: vec![0; SPECTRUM_SIZE],
            sound: vec![0; 2 * FOLDED],
            spectrum_out: vec![0; SPECTRUM_OUT_SIZE],
            sound_out: vec![0; SOURCES * 2 * FOLDED],
        }
    }
}

impl Folded {
    /// Takes in a piece.
    pub fn fold(&mut self, spectrum: &[f32], sound: &[f32]) {
        halve(spectrum, &mut self.spectrum);
        let rows = self.sound.as_chunks_mut::<FOLDED>().0;
        for (row, channel) in rows.iter_mut().zip(sound.as_chunks::<SEGMENT>().0) {
            halve(channel, row);
        }
    }

    /// Gives the parts of the piece. False when a number in them was too big
    /// for half precision.
    pub fn unfold(&self, spectrum: &mut [f32], sound: &mut [f32]) -> bool {
        let mut good = double(&self.spectrum_out, spectrum);
        let rows = self.sound_out.as_chunks::<FOLDED>().0;
        for (row, channel) in rows.iter().zip(sound.as_chunks_mut::<SEGMENT>().0) {
            good &= double(row, channel);
        }
        good
    }
}

fn halve(from: &[f32], to: &mut [u16]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to = narrow(*from);
    }
}

fn double(from: &[u16], to: &mut [f32]) -> bool {
    let mut most = 0;
    for (to, from) in to.iter_mut().zip(from) {
        *to = widen(*from);
        most = most.max(from & 0x7fff);
    }
    most < 0x7c00
}

/// Writes one stage of the model at `model` to `to`, in half precision.
pub fn write_stage(model: &Path, to: &Path, stage: Stage) -> Result<(), ModelError> {
    let weights = Weights::open(model)?;
    check(&weights)?;
    let mut graph = Graph::new(&weights, Precision::Half);
    graph.outside = FLOAT16;
    match stage {
        Stage::SpectrumIn => spectrum_in(&mut graph),
        Stage::SoundIn => sound_in(&mut graph),
        Stage::Listen => listen(&mut graph),
        Stage::SpectrumOut => spectrum_out(&mut graph),
        Stage::SoundOut => sound_out(&mut graph),
    }
    store(&graph, to)
}

const HIGH: Branch = Branch {
    prefix: "",
    sound: false,
    exact: true,
};

/// The shape of what the spectrum's layer `index` gives.
fn rows_shape(index: usize) -> [usize; 4] {
    [
        1,
        CHANNELS[index],
        BINS / STRIDE.pow(index as u32 + 1),
        FRAMES,
    ]
}

/// The shape of what the sound's layer `index` gives.
fn sound_shape(index: usize) -> [usize; 4] {
    [
        1,
        CHANNELS[index],
        FOLDS,
        FOLD / STRIDE.pow(index as u32 + 1),
    ]
}

fn input(graph: &mut Graph, name: &str, shape: [usize; 4]) -> Value {
    graph
        .ends
        .push((field::GRAPH_INPUT, name.to_owned(), shape));
    name.to_owned()
}

fn output(graph: &mut Graph, from: &str, name: &str, shape: [usize; 4]) {
    graph
        .ends
        .push((field::GRAPH_OUTPUT, name.to_owned(), shape));
    graph.node_to("Identity", &[from], &[name], &[]);
}

fn spectrum_in(graph: &mut Graph) {
    let mut rows = input(graph, "spectrum", [1, PARTS, BINS, FRAMES]);
    for index in 0..LAYERS {
        let count = BINS / STRIDE.pow(index as u32);
        rows = HIGH.encode(graph, &rows, index, count, FRAMES);
        if index == 0 {
            rows = pitch(graph, &rows);
        }
        output(graph, &rows, &format!("rows_{index}"), rows_shape(index));
    }
}

fn spectrum_out(graph: &mut Graph) {
    let mut rows = input(graph, "rows", rows_shape(LAYERS - 1));
    for level in (0..LAYERS).rev() {
        let skip = input(graph, &format!("rows_{level}"), rows_shape(level));
        let count = BINS / STRIDE.pow(level as u32 + 1);
        rows = HIGH.decode(graph, &rows, &skip, level, count, [0, 0]);
    }
    output(
        graph,
        &rows,
        "spectrum_out",
        [1, SOURCES * PARTS, BINS, FRAMES],
    );
}

fn sound_in(graph: &mut Graph) {
    let mut sound = input(graph, "sound", [1, 2, FOLDS, FOLD]);
    for index in 0..LAYERS {
        let name = format!("tencoder.{index}");
        let channels = CHANNELS[index];
        let inputs = if index == 0 { 2 } else { CHANNELS[index - 1] };
        let steps = FOLD / STRIDE.pow(index as u32);
        let wide = graph.reach(&sound, inputs, PAD, steps);
        let walk = Steps {
            stride: [1, STRIDE],
            ..Steps::default()
        };
        let shape = [channels, inputs, 1, KERNEL];
        let made = graph.convolve(&wide, &format!("{name}.conv"), shape, &walk);
        let made = graph.gelu(&made);
        let made = graph.correct(made, &name, channels, steps / STRIDE);
        let shape = [2 * channels, channels, 1, 1];
        let made = graph.convolve(&made, &format!("{name}.rewrite"), shape, &Steps::default());
        sound = graph.gate(&made);
        output(graph, &sound, &format!("sound_{index}"), sound_shape(index));
    }
}

fn sound_out(graph: &mut Graph) {
    let mut sound = input(graph, "waves", sound_shape(LAYERS - 1));
    for level in (0..LAYERS).rev() {
        let skip = input(graph, &format!("sound_{level}"), sound_shape(level));
        let name = format!("tdecoder.{}", LAYERS - 1 - level);
        let channels = CHANNELS[level];
        let outputs = if level == 0 {
            SOURCES * 2
        } else {
            CHANNELS[level - 1]
        };
        let steps = sound_shape(level)[3];
        let whole = graph.add(&sound, &skip);
        let wide = graph.reach(&whole, channels, 1, steps);
        let shape = [2 * channels, channels, 1, 3];
        let made = graph.convolve(&wide, &format!("{name}.rewrite"), shape, &Steps::default());
        let made = graph.gate(&made);
        let made = graph.correct(made, &name, channels, steps);
        let wide = graph.reach(&made, channels, 1, steps);
        sound = graph.stretch(
            &wide,
            &format!("{name}.conv_tr"),
            [channels, outputs],
            steps,
        );
        if level > 0 {
            sound = graph.gelu(&sound);
        }
    }
    output(graph, &sound, "sound_out", [1, SOURCES * 2, FOLDS, FOLD]);
}

/// Tokens as a picture `[1, channel, FRAMES, across]`.
struct Picture {
    value: Value,
    across: usize,
}

impl Picture {
    fn count(&self) -> usize {
        FRAMES * self.across
    }
}

fn listen(graph: &mut Graph) {
    let bottom = CHANNELS[LAYERS - 1];
    let rows = input(graph, "rows_3", rows_shape(LAYERS - 1));
    let sound = input(graph, "sound_3", sound_shape(LAYERS - 1));
    let rows = graph.turn(&rows, [0, 1, 3, 2]);
    let across = sound_shape(LAYERS - 1)[3];
    let mut meet = |from: &str, end: &str, places: &[f32], across: usize| {
        let name = format!("channel_upsampler{end}");
        let shape = [WIDTH, bottom, 1, 1];
        let made = graph.convolve(from, &name, shape, &Steps::default());
        let made = graph.channel_norm(&made, &format!("crosstransformer.norm_in{end}"));
        // From `[token, channel]` to the order of a picture.
        let count = FRAMES * across;
        let turned: Vec<f32> = (0..WIDTH * count)
            .map(|at| places[at % count * WIDTH + at / count])
            .collect();
        let places = graph.floats(&[1, WIDTH, FRAMES, across], &turned);
        Picture {
            value: graph.add(&made, &places),
            across,
        }
    };
    let mut tones = meet(&rows, "", &spectrum_places(), LOW_ROWS);
    let mut waves = meet(&sound, "_t", &sound_places(FRAMES * across), across);
    for index in 0..DEPTH {
        let crossed = index % 2 == 1;
        let name = |branch| format!("crosstransformer.{branch}.{index}");
        let next = graph.attend(&tones, crossed.then_some(&waves), &name("layers"));
        waves = graph.attend(&waves, crossed.then_some(&tones), &name("layers_t"));
        tones = next;
    }
    let mut part = |from: &str, end: &str| {
        let name = format!("channel_downsampler{end}");
        graph.convolve(from, &name, [bottom, WIDTH, 1, 1], &Steps::default())
    };
    let rows = part(&tones.value, "");
    let sound = part(&waves.value, "_t");
    let rows = graph.turn(&rows, [0, 1, 3, 2]);
    output(graph, &rows, "rows", rows_shape(LAYERS - 1));
    output(graph, &sound, "waves", sound_shape(LAYERS - 1));
}

impl Graph<'_> {
    fn slice(&mut self, from: &str, axis: usize, start: usize, end: usize) -> Value {
        let (start, end, axis) = (
            self.sizes(&[start]),
            self.sizes(&[end]),
            self.sizes(&[axis]),
        );
        self.node("Slice", &[from, &start, &end, &axis], &[])
    }

    /// Gives every row `far` steps of the rows before and after it. There is
    /// silence before the first and after the last.
    fn reach(&mut self, from: &str, channels: usize, far: usize, steps: usize) -> Value {
        let silence = self.floats(&[1, channels, 1, far], &vec![0.0; channels * far]);
        let before = self.slice(from, 3, steps - far, steps);
        let before = self.slice(&before, 2, 0, FOLDS - 1);
        let before = self.node("Concat", &[&silence, &before], &[Int("axis", 2)]);
        let after = self.slice(from, 3, 0, far);
        let after = self.slice(&after, 2, 1, FOLDS);
        let after = self.node("Concat", &[&after, &silence], &[Int("axis", 2)]);
        self.node("Concat", &[&before, from, &after], &[Int("axis", 3)])
    }

    /// Makes every row four times as long. The Hexagon NPU loses most of the
    /// digits in a ConvTranspose, so an ordinary convolution does it.
    fn stretch(
        &mut self,
        wide: &str,
        name: &str,
        [inputs, outputs]: [usize; 2],
        steps: usize,
    ) -> Value {
        let (weight, bias) = self.steps_as_channels(name, [inputs, outputs], [1, 3]);
        let kernel = [Ints("kernel_shape", &[1, 3])];
        let long = self.node("Conv", &[wide, &weight, &bias], &kernel);
        let long = self.reshape(&long, &[1, outputs, STRIDE, FOLDS * steps]);
        let long = self.turn(&long, [0, 1, 3, 2]);
        self.reshape(&long, &[1, outputs, FOLDS, STRIDE * steps])
    }

    /// `stretch` for a picture of tones: four times as many rows.
    pub(super) fn heighten(
        &mut self,
        from: &str,
        name: &str,
        [inputs, outputs]: [usize; 2],
        rows: usize,
    ) -> Value {
        let (weight, bias) = self.steps_as_channels(name, [inputs, outputs], [3, 1]);
        let kernel = [Ints("kernel_shape", &[3, 1]), Ints("pads", &[1, 0, 1, 0])];
        let high = self.node("Conv", &[from, &weight, &bias], &kernel);
        let high = self.reshape(&high, &[outputs, STRIDE, rows, FRAMES]);
        let high = self.turn(&high, [0, 2, 1, 3]);
        self.reshape(&high, &[1, outputs, STRIDE * rows, FRAMES])
    }

    /// The mean of everything: of each row first, so that no sum gets long.
    fn mean(&mut self, from: &str) -> Value {
        let rows = self.node(
            "ReduceMean",
            &[from],
            &[Ints("axes", &[1, 3]), Int("keepdims", 1)],
        );
        self.node(
            "ReduceMean",
            &[&rows],
            &[Ints("axes", &[2]), Int("keepdims", 1)],
        )
    }

    /// A norm over the whole picture, then a scale for every channel. `small`
    /// keeps the squares inside what half precision can hold.
    fn whole_norm(&mut self, from: &str, name: &str, channels: usize, small: f32) -> Value {
        let mean = self.mean(from);
        let even = self.node("Sub", &[from, &mean], &[]);
        let small_value = self.floats(&[1], &[small]);
        let even = if small == 1.0 {
            even
        } else {
            self.scale(&even, &small_value)
        };
        let square = self.scale(&even, &even);
        let spread = self.mean(&square);
        let little = self.floats(&[1], &[EPSILON * small * small]);
        let spread = self.add(&spread, &little);
        let spread = self.node("Sqrt", &[&spread], &[]);
        let one = self.floats(&[1], &[1.0]);
        let less = self.node("Div", &[&one, &spread], &[]);
        let even = self.scale(&even, &less);
        let scale = self.weight(&format!("{name}.weight"), &[1, channels, 1, 1]);
        let shift = self.weight(&format!("{name}.bias"), &[1, channels, 1, 1]);
        let scaled = self.scale(&even, &scale);
        self.add(&scaled, &shift)
    }

    /// `residual` for the folded sound.
    fn correct(&mut self, from: Value, name: &str, channels: usize, steps: usize) -> Value {
        let mut whole = from;
        for step in 0..2 {
            let name = format!("{name}.dconv.layers.{step}");
            let spread = 1 << step;
            let (hidden, wide) = (channels / 8, 2 * channels);
            let made = self.reach(&whole, channels, spread, steps);
            let walk = Steps {
                spread: [1, spread],
                ..Steps::default()
            };
            let shape = [hidden, channels, 1, 3];
            let made = self.convolve(&made, &format!("{name}.0"), shape, &walk);
            let made = self.whole_norm(&made, &format!("{name}.1"), hidden, 1.0);
            let made = self.gelu(&made);
            let shape = [wide, hidden, 1, 1];
            let made = self.convolve(&made, &format!("{name}.3"), shape, &Steps::default());
            let made = self.whole_norm(&made, &format!("{name}.4"), wide, 1.0);
            let made = self.gate(&made);
            let scale = self.weight(&format!("{name}.6.scale"), &[1, channels, 1, 1]);
            let made = self.scale(&made, &scale);
            whole = self.add(&whole, &made);
        }
        whole
    }

    /// A norm over the channels of every token.
    fn channel_norm(&mut self, from: &str, name: &str) -> Value {
        let last = self.turn(from, [0, 2, 3, 1]);
        let even = self.token_norm(&last, name);
        self.turn(&even, [0, 3, 1, 2])
    }

    /// `listen` for tokens that are a picture, head by head.
    fn attend(&mut self, tokens: &Picture, others: Option<&Picture>, name: &str) -> Picture {
        let (attention, norms) = if others.is_some() {
            ("cross_attn", ["norm1", "norm2", "norm3"])
        } else {
            ("self_attn", ["norm1", "norm1", "norm2"])
        };
        let asking = self.channel_norm(&tokens.value, &format!("{name}.{}", norms[0]));
        let (heard, heard_count) = match others {
            Some(others) => {
                let norm = format!("{name}.{}", norms[1]);
                (self.channel_norm(&others.value, &norm), others.count())
            }
            None => (asking.clone(), tokens.count()),
        };
        let count = tokens.count();
        let plain = Steps::default();
        let mut heads = |index: usize, from: &str, count: usize, back: bool| -> Vec<Value> {
            let weight = format!("{name}.{attention}.in_proj_weight");
            let weight = self.part(&weight, &[WIDTH, WIDTH, 1, 1], index, 3);
            let bias = format!("{name}.{attention}.in_proj_bias");
            let bias = self.part(&bias, &[WIDTH], index, 3);
            let made = self.node(
                "Conv",
                &[from, &weight, &bias],
                &[Ints("kernel_shape", &[1, 1])],
            );
            let made = self.turn(&made, [0, 2, 3, 1]);
            let made = self.reshape(&made, &[1, 1, count, WIDTH]);
            let names: Vec<Value> = (0..HEADS).map(|_| self.name("value")).collect();
            let places: Vec<&str> = names.iter().map(String::as_str).collect();
            self.node_to("Split", &[&made], &places, &[Int("axis", 3)]);
            if back {
                names
                    .iter()
                    .map(|one| self.turn(one, [0, 1, 3, 2]))
                    .collect()
            } else {
                names
            }
        };
        let ask = heads(0, &asking, count, false);
        let offer = heads(1, &heard, heard_count, true);
        let give = heads(2, &heard, heard_count, false);
        let root = self.floats(&[1], &[1.0 / (HEAD as f32).sqrt()]);
        let mut mixed = Vec::new();
        for ((ask, offer), give) in ask.iter().zip(&offer).zip(&give) {
            let ask = self.scale(ask, &root);
            let pieces: Vec<Value> = (0..count / PIECE).map(|_| self.name("value")).collect();
            let places: Vec<&str> = pieces.iter().map(String::as_str).collect();
            self.node_to("Split", &[&ask], &places, &[Int("axis", 2)]);
            let made: Vec<Value> = pieces
                .iter()
                .map(|ask| {
                    let scores = self.node("MatMul", &[ask, offer], &[]);
                    let scores = self.node("Softmax", &[&scores], &[Int("axis", 3)]);
                    self.node("MatMul", &[&scores, give], &[])
                })
                .collect();
            let made: Vec<&str> = made.iter().map(String::as_str).collect();
            mixed.push(self.node("Concat", &made, &[Int("axis", 2)]));
        }
        let mixed: Vec<&str> = mixed.iter().map(String::as_str).collect();
        let mixed = self.node("Concat", &mixed, &[Int("axis", 3)]);
        let mixed = self.reshape(&mixed, &[1, FRAMES, tokens.across, WIDTH]);
        let mixed = self.turn(&mixed, [0, 3, 1, 2]);
        let join = format!("{name}.{attention}.out_proj");
        let joined = self.convolve(&mixed, &join, [WIDTH, WIDTH, 1, 1], &plain);
        let scale = self.weight(&format!("{name}.gamma_1.scale"), &[1, WIDTH, 1, 1]);
        let joined = self.scale(&joined, &scale);
        let whole = self.add(&tokens.value, &joined);

        let even = self.channel_norm(&whole, &format!("{name}.{}", norms[2]));
        let hidden = self.convolve(
            &even,
            &format!("{name}.linear1"),
            [HIDDEN, WIDTH, 1, 1],
            &plain,
        );
        let hidden = self.gelu(&hidden);
        let made = self.convolve(
            &hidden,
            &format!("{name}.linear2"),
            [WIDTH, HIDDEN, 1, 1],
            &plain,
        );
        let scale = self.weight(&format!("{name}.gamma_2.scale"), &[1, WIDTH, 1, 1]);
        let made = self.scale(&made, &scale);
        let whole = self.add(&whole, &made);
        Picture {
            value: self.whole_norm(&whole, &format!("{name}.norm_out"), WIDTH, 1.0 / 16.0),
            across: tokens.across,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_comes_back_from_its_rows() {
        let mut piece = Folded::default();
        let spectrum: Vec<f32> = (0..SPECTRUM_SIZE).map(|at| (at % 2048) as f32).collect();
        let sound: Vec<f32> = (0..2 * SEGMENT)
            .map(|at| (at / SEGMENT) as f32 + (at % SEGMENT % 1024) as f32 / 1024.0)
            .collect();
        piece.fold(&spectrum, &sound);
        // The right channel starts on a row of its own, after silence.
        assert_eq!(piece.sound[SEGMENT..FOLDED], [0; FOLDED - SEGMENT]);
        assert_eq!(widen(piece.sound[FOLDED + 512]), 1.5);

        piece.spectrum_out = piece.spectrum.repeat(SOURCES);
        piece.sound_out = piece.sound.repeat(SOURCES);
        let mut spectrum_out = vec![0.0; SPECTRUM_OUT_SIZE];
        let mut sound_out = vec![0.0; SOURCES * 2 * SEGMENT];
        assert!(piece.unfold(&mut spectrum_out, &mut sound_out));
        assert!(spectrum_out == spectrum.repeat(SOURCES));
        assert!(sound_out == sound.repeat(SOURCES));
        piece.sound_out[7] = narrow(f32::INFINITY);
        assert!(!piece.unfold(&mut spectrum_out, &mut sound_out));
    }
}
