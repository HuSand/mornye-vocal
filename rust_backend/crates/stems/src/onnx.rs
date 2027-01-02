//! Writes the network as an ONNX graph, so the graphics processor or the
//! neural processor of a device can run it. The numbers come from the same
//! model file the processor reads, so nobody downloads a second one.
//!
//! The graph starts after the spectrum is made and ends before it is turned
//! back into sound, and takes one segment. Both branches are four-dimensional
//! pictures `[1, channel, row, time]`, with a single row for the sound, which
//! is the shape every runtime knows best.

use crate::fourier::BINS;
use crate::network::{
    CHANNELS, DEPTH, FRAMES, HEAD, HEADS, HIDDEN, KERNEL, LAYERS, LOW_ROWS, PAD, PARTS, PITCH,
    SEGMENT, SOURCES, STRIDE, WIDTH, check, sound_places, spectrum_places,
};
use crate::weights::{ModelError, Weights};
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;

/// How the numbers of the graph are kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Precision {
    /// Half precision, as in the model file.
    Half,
    Full,
}

/// Writes the model at `model` to `to`.
pub fn write(model: &Path, to: &Path, precision: Precision) -> Result<(), ModelError> {
    let weights = Weights::open(model)?;
    check(&weights)?;
    let mut graph = Graph::new(&weights, precision);
    build(&mut graph);
    store(&graph, to)
}

fn store(graph: &Graph, to: &Path) -> Result<(), ModelError> {
    let mut file = BufWriter::new(std::fs::File::create(to)?);
    graph.save(&mut file)?;
    file.into_inner()
        .map_err(std::io::IntoInnerError::into_error)?
        .sync_all()?;
    Ok(())
}

/// The fields of the messages in `onnx.proto` that are written here.
mod field {
    pub const MODEL_IR: u32 = 1;
    pub const MODEL_PRODUCER: u32 = 2;
    pub const MODEL_GRAPH: u32 = 7;
    pub const MODEL_OPSET: u32 = 8;
    pub const OPSET_DOMAIN: u32 = 1;
    pub const OPSET_VERSION: u32 = 2;
    pub const GRAPH_NODE: u32 = 1;
    pub const GRAPH_NAME: u32 = 2;
    pub const GRAPH_TENSOR: u32 = 5;
    pub const GRAPH_INPUT: u32 = 11;
    pub const GRAPH_OUTPUT: u32 = 12;
    pub const NODE_INPUT: u32 = 1;
    pub const NODE_OUTPUT: u32 = 2;
    pub const NODE_NAME: u32 = 3;
    pub const NODE_KIND: u32 = 4;
    pub const NODE_ATTRIBUTE: u32 = 5;
    pub const NODE_DOMAIN: u32 = 7;
    pub const ATTRIBUTE_NAME: u32 = 1;
    pub const ATTRIBUTE_FLOAT: u32 = 2;
    pub const ATTRIBUTE_INT: u32 = 3;
    pub const ATTRIBUTE_INTS: u32 = 8;
    pub const ATTRIBUTE_TYPE: u32 = 20;
    pub const TENSOR_SHAPE: u32 = 1;
    pub const TENSOR_TYPE: u32 = 2;
    pub const TENSOR_NAME: u32 = 8;
    pub const TENSOR_DATA: u32 = 9;
}

const FLOAT: u64 = 1;
const INT64: u64 = 7;
const FLOAT16: u64 = 10;

/// What is added inside the root of every norm.
const EPSILON: f32 = 1e-5;

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value > 127 {
        out.push(value as u8 | 128);
        value >>= 7;
    }
    out.push(value as u8);
}

fn number(out: &mut Vec<u8>, field: u32, value: u64) {
    varint(out, u64::from(field) << 3);
    varint(out, value);
}

fn header(out: &mut Vec<u8>, field: u32, size: usize) {
    varint(out, u64::from(field) << 3 | 2);
    varint(out, size as u64);
}

fn bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
    header(out, field, data.len());
    out.extend_from_slice(data);
}

/// The nearest number in half precision, to even where two are as near.
fn narrow(value: f32) -> u16 {
    let sign = (value.to_bits() >> 16) as u16 & 0x8000;
    let size = value.abs();
    // Below this all numbers lie equally far apart.
    const STEP: f32 = 1.0 / (1 << 24) as f32;
    if size < 1024.0 * STEP {
        return sign | (size / STEP).round_ties_even() as u16;
    }
    if size >= 65_520.0 {
        return sign | 0x7c00;
    }
    let bits = size.to_bits() - (112 << 23);
    let (kept, rest) = (bits >> 13, bits & 0x1fff);
    let up = rest > 0x1000 || rest == 0x1000 && kept & 1 == 1;
    sign | (kept + u32::from(up)) as u16
}

enum Attribute<'a> {
    Int(&'a str, i64),
    Ints(&'a str, &'a [usize]),
    Float(&'a str, f32),
}
use Attribute::{Float, Int, Ints};

/// The numbers of a tensor: from the model file, in half precision, or ready.
enum Data {
    Model(Range<usize>),
    Ready(Vec<u8>),
}

struct Tensor {
    /// Everything but the numbers.
    head: Vec<u8>,
    data: Data,
}

struct Graph<'a> {
    weights: &'a Weights,
    precision: Precision,
    nodes: Vec<u8>,
    tensors: Vec<Tensor>,
    names: usize,
    /// What goes in and comes out: the field, the name and the shape.
    ends: Vec<(u32, String, [usize; 4])>,
    /// The kind of the numbers that go in and come out.
    outside: u64,
}

type Value = String;

impl<'a> Graph<'a> {
    fn new(weights: &'a Weights, precision: Precision) -> Self {
        Self {
            weights,
            precision,
            nodes: Vec::new(),
            tensors: Vec::new(),
            names: 0,
            ends: Vec::new(),
            outside: FLOAT,
        }
    }

    fn name(&mut self, kind: &str) -> String {
        self.names += 1;
        format!("{kind}_{}", self.names)
    }

    fn float(&self) -> u64 {
        match self.precision {
            Precision::Half => FLOAT16,
            Precision::Full => FLOAT,
        }
    }

    fn tensor(&mut self, kind: u64, shape: &[usize], data: Data) -> Value {
        let name = self.name("tensor");
        let mut head = Vec::new();
        for size in shape {
            number(&mut head, field::TENSOR_SHAPE, *size as u64);
        }
        number(&mut head, field::TENSOR_TYPE, kind);
        bytes(&mut head, field::TENSOR_NAME, name.as_bytes());
        self.tensors.push(Tensor { head, data });
        name
    }

    /// Numbers of the model file, all of them or the part `index` of `parts`.
    fn part(&mut self, name: &str, shape: &[usize], index: usize, parts: usize) -> Value {
        let all = self.weights.place(name);
        let size = all.len() / parts;
        let start = all.start + index * size;
        debug_assert_eq!(size, shape.iter().product::<usize>() * 2);
        self.tensor(self.float(), shape, Data::Model(start..start + size))
    }

    fn weight(&mut self, name: &str, shape: &[usize]) -> Value {
        self.part(name, shape, 0, 1)
    }

    fn floats(&mut self, shape: &[usize], data: &[f32]) -> Value {
        let data = match self.precision {
            Precision::Half => data.iter().flat_map(|v| narrow(*v).to_le_bytes()).collect(),
            Precision::Full => data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        self.tensor(self.float(), shape, Data::Ready(data))
    }

    fn node(&mut self, kind: &str, inputs: &[&str], attributes: &[Attribute]) -> Value {
        let out = self.name("value");
        self.node_to(kind, inputs, &[&out], attributes);
        out
    }

    fn node_to(&mut self, kind: &str, inputs: &[&str], outputs: &[&str], with: &[Attribute]) {
        let mut node = Vec::new();
        for input in inputs {
            bytes(&mut node, field::NODE_INPUT, input.as_bytes());
        }
        for output in outputs {
            bytes(&mut node, field::NODE_OUTPUT, output.as_bytes());
        }
        let name = self.name(kind);
        bytes(&mut node, field::NODE_NAME, name.as_bytes());
        bytes(&mut node, field::NODE_KIND, kind.as_bytes());
        for attribute in with {
            let mut out = Vec::new();
            let (name, kind) = match attribute {
                Float(name, value) => {
                    varint(&mut out, u64::from(field::ATTRIBUTE_FLOAT) << 3 | 5);
                    out.extend_from_slice(&value.to_le_bytes());
                    (name, 1)
                }
                Int(name, value) => {
                    number(&mut out, field::ATTRIBUTE_INT, *value as u64);
                    (name, 2)
                }
                Ints(name, values) => {
                    for value in *values {
                        number(&mut out, field::ATTRIBUTE_INTS, *value as u64);
                    }
                    (name, 7)
                }
            };
            bytes(&mut out, field::ATTRIBUTE_NAME, name.as_bytes());
            number(&mut out, field::ATTRIBUTE_TYPE, kind);
            bytes(&mut node, field::NODE_ATTRIBUTE, &out);
        }
        if kind == "Gelu" {
            bytes(&mut node, field::NODE_DOMAIN, b"com.microsoft");
        }
        bytes(&mut self.nodes, field::GRAPH_NODE, &node);
    }

    fn add(&mut self, a: &str, b: &str) -> Value {
        self.node("Add", &[a, b], &[])
    }

    fn scale(&mut self, a: &str, b: &str) -> Value {
        self.node("Mul", &[a, b], &[])
    }

    fn gelu(&mut self, from: &str) -> Value {
        self.node("Gelu", &[from], &[])
    }

    fn turn(&mut self, from: &str, order: [usize; 4]) -> Value {
        self.node("Transpose", &[from], &[Ints("perm", &order)])
    }

    fn sizes(&mut self, sizes: &[usize]) -> Value {
        let data = sizes.iter().flat_map(|size| (*size as i64).to_le_bytes());
        self.tensor(INT64, &[sizes.len()], Data::Ready(data.collect()))
    }

    fn reshape(&mut self, from: &str, shape: &[usize]) -> Value {
        let shape = self.sizes(shape);
        self.node("Reshape", &[from, &shape], &[])
    }

    /// Half of the channels says how much of the other half goes through.
    fn gate(&mut self, from: &str) -> Value {
        let (value, gate) = (self.name("value"), self.name("value"));
        self.node_to("Split", &[from], &[&value, &gate], &[Int("axis", 1)]);
        // A sigmoid, written with a tanh: Windows folds a Sigmoid into the step
        // before the Split and then returns wrong numbers.
        let half = self.floats(&[1], &[0.5]);
        let gate = self.scale(&gate, &half);
        let gate = self.node("Tanh", &[&gate], &[]);
        let gate = self.scale(&gate, &half);
        let gate = self.add(&gate, &half);
        self.scale(&value, &gate)
    }

    /// Makes the mean 0 and the spread 1, of every row or of all tokens.
    fn even(&mut self, from: &str, rows: usize) -> Value {
        let scale = self.floats(&[rows], &vec![1.0; rows]);
        let shift = self.floats(&[rows], &vec![0.0; rows]);
        let with = [Float("epsilon", EPSILON)];
        self.node("InstanceNormalization", &[from, &scale, &shift], &with)
    }

    /// A norm over all channels of a row, then a scale for every channel.
    /// Graphics processors are quicker at it with the channels last.
    fn norm(&mut self, from: &str, name: &str, channels: usize, rows: usize) -> Value {
        let by_row = self.turn(from, [0, 2, 3, 1]);
        let even = self.even(&by_row, rows);
        let even = self.turn(&even, [0, 3, 1, 2]);
        let scale = self.weight(&format!("{name}.weight"), &[1, channels, 1, 1]);
        let shift = self.weight(&format!("{name}.bias"), &[1, channels, 1, 1]);
        let scaled = self.scale(&even, &scale);
        self.add(&scaled, &shift)
    }

    fn convolve(&mut self, from: &str, name: &str, shape: [usize; 4], with: &Steps) -> Value {
        let outputs = shape[if with.back { 1 } else { 0 }];
        let weight = self.weight(&format!("{name}.weight"), &shape);
        let bias = self.weight(&format!("{name}.bias"), &[outputs]);
        let kind = if with.back { "ConvTranspose" } else { "Conv" };
        self.node(
            kind,
            &[from, &weight, &bias],
            &[
                Ints("kernel_shape", &shape[2..]),
                Ints("strides", &with.stride),
                Ints("dilations", &with.spread),
                Ints("pads", &with.pads),
            ],
        )
    }

    /// The numbers of a ConvTranspose for an ordinary convolution that makes the
    /// four new steps as channels.
    fn steps_as_channels(
        &mut self,
        name: &str,
        [inputs, outputs]: [usize; 2],
        kernel: [usize; 2],
    ) -> (Value, Value) {
        let weight = self.weights.get(&format!("{name}.weight"));
        let bias = self.weights.get(&format!("{name}.bias"));
        let made = STRIDE * outputs;
        let mut turned = vec![0.0; made * inputs * 3];
        for (at, value) in turned.iter_mut().enumerate() {
            let (row, input, step) = (at / (3 * inputs), at / 3 % inputs, at % 3);
            // The step before, the same one and the one after.
            let place = (row % STRIDE + PAD + STRIDE).checked_sub(STRIDE * step);
            if let Some(place) = place.filter(|place| *place < KERNEL) {
                *value = weight[(input * outputs + row / STRIDE) * KERNEL + place];
            }
        }
        let bias: Vec<f32> = (0..made).map(|row| bias[row / STRIDE]).collect();
        let weight = self.floats(&[made, inputs, kernel[0], kernel[1]], &turned);
        (weight, self.floats(&[made], &bias))
    }

    /// Makes a sound of `time` steps four times as long and keeps `wanted` of
    /// them. This is a ConvTranspose, but ONNX Runtime's WebGPU works out its
    /// places in half precision and loses them after 2048 steps. So an
    /// ordinary convolution makes the four new steps as channels.
    fn lengthen(
        &mut self,
        from: &str,
        name: &str,
        [inputs, outputs]: [usize; 2],
        [time, wanted]: [usize; 2],
    ) -> Value {
        let (weight, bias) = self.steps_as_channels(name, [inputs, outputs], [1, 3]);
        let long = self.node(
            "Conv",
            &[from, &weight, &bias],
            &[Ints("kernel_shape", &[1, 3]), Ints("pads", &[0, 1, 0, 1])],
        );
        let long = self.reshape(&long, &[1, outputs, STRIDE, time]);
        let long = self.turn(&long, [0, 1, 3, 2]);
        let long = self.reshape(&long, &[1, outputs, 1, STRIDE * time]);
        if wanted == STRIDE * time {
            return long;
        }
        let (start, end, axis) = (self.sizes(&[0]), self.sizes(&[wanted]), self.sizes(&[3]));
        self.node("Slice", &[&long, &start, &end, &axis], &[])
    }

    /// The small convolutions over time that correct what a step made.
    fn residual(&mut self, from: Value, name: &str, channels: usize, rows: usize) -> Value {
        let mut whole = from;
        for step in 0..2 {
            let name = format!("{name}.dconv.layers.{step}");
            let spread = 1 << step;
            let steps = Steps {
                spread: [1, spread],
                pads: [0, spread, 0, spread],
                ..Steps::default()
            };
            let (hidden, wide) = (channels / 8, 2 * channels);
            let made = self.convolve(
                &whole,
                &format!("{name}.0"),
                [hidden, channels, 1, 3],
                &steps,
            );
            let made = self.norm(&made, &format!("{name}.1"), hidden, rows);
            let made = self.gelu(&made);
            let shape = [wide, hidden, 1, 1];
            let made = self.convolve(&made, &format!("{name}.3"), shape, &Steps::default());
            let made = self.norm(&made, &format!("{name}.4"), wide, rows);
            let made = self.gate(&made);
            let scale = self.weight(&format!("{name}.6.scale"), &[1, channels, 1, 1]);
            let made = self.scale(&made, &scale);
            whole = self.add(&whole, &made);
        }
        whole
    }

    /// Multiplies tokens `[token, channel]`.
    fn project(&mut self, tokens: &str, weight: &str, bias: &str) -> Value {
        self.node("Gemm", &[tokens, weight, bias], &[Int("transB", 1)])
    }

    fn layer(&mut self, tokens: &str, name: &str, inputs: usize, outputs: usize) -> Value {
        let weight = self.weight(&format!("{name}.weight"), &[outputs, inputs]);
        let bias = self.weight(&format!("{name}.bias"), &[outputs]);
        self.project(tokens, &weight, &bias)
    }

    fn token_norm(&mut self, tokens: &str, name: &str) -> Value {
        let scale = self.weight(&format!("{name}.weight"), &[WIDTH]);
        let shift = self.weight(&format!("{name}.bias"), &[WIDTH]);
        self.node(
            "LayerNormalization",
            &[tokens, &scale, &shift],
            &[Int("axis", -1), Float("epsilon", EPSILON)],
        )
    }

    /// One layer of the transformer: `tokens` listen to `others`, or to
    /// themselves.
    fn listen(&mut self, tokens: &Tokens, others: Option<&Tokens>, name: &str) -> Tokens {
        let (attention, norms) = if others.is_some() {
            ("cross_attn", ["norm1", "norm2", "norm3"])
        } else {
            ("self_attn", ["norm1", "norm1", "norm2"])
        };
        let count = tokens.count;
        let asking = self.token_norm(&tokens.value, &format!("{name}.{}", norms[0]));
        let (heard, heard_count) = match others {
            Some(others) => {
                let norm = format!("{name}.{}", norms[1]);
                (self.token_norm(&others.value, &norm), others.count)
            }
            None => (asking.clone(), count),
        };
        let mut heads = |index: usize, from: &str, count: usize, order: [usize; 4]| {
            let weight = format!("{name}.{attention}.in_proj_weight");
            let weight = self.part(&weight, &[WIDTH, WIDTH], index, 3);
            let bias = format!("{name}.{attention}.in_proj_bias");
            let bias = self.part(&bias, &[WIDTH], index, 3);
            let made = self.project(from, &weight, &bias);
            let made = self.reshape(&made, &[1, count, HEADS, HEAD]);
            self.turn(&made, order)
        };
        let ask = heads(0, &asking, count, [0, 2, 1, 3]);
        let offer = heads(1, &heard, heard_count, [0, 2, 3, 1]);
        let give = heads(2, &heard, heard_count, [0, 2, 1, 3]);
        // Scaled first: the products would need more room in half precision.
        let root = self.floats(&[1], &[1.0 / (HEAD as f32).sqrt()]);
        let ask = self.scale(&ask, &root);
        // In pieces: the scores of all tokens at once take a phone's graphics
        // processor 400 MB more and are not ready any sooner.
        let pieces: Vec<Value> = (0..count / PIECE).map(|_| self.name("value")).collect();
        let places: Vec<&str> = pieces.iter().map(String::as_str).collect();
        self.node_to("Split", &[&ask], &places, &[Int("axis", 2)]);
        let mixed: Vec<Value> = pieces
            .iter()
            .map(|ask| {
                let scores = self.node("MatMul", &[ask, &offer], &[]);
                let scores = self.node("Softmax", &[&scores], &[Int("axis", 3)]);
                self.node("MatMul", &[&scores, &give], &[])
            })
            .collect();
        let mixed: Vec<&str> = mixed.iter().map(String::as_str).collect();
        let mixed = self.node("Concat", &mixed, &[Int("axis", 2)]);
        let mixed = self.turn(&mixed, [0, 2, 1, 3]);
        let mixed = self.reshape(&mixed, &[count, WIDTH]);
        let join = format!("{name}.{attention}.out_proj");
        let joined = self.layer(&mixed, &join, WIDTH, WIDTH);
        let scale = self.weight(&format!("{name}.gamma_1.scale"), &[1, WIDTH]);
        let joined = self.scale(&joined, &scale);
        let whole = self.add(&tokens.value, &joined);

        let even = self.token_norm(&whole, &format!("{name}.{}", norms[2]));
        let hidden = self.layer(&even, &format!("{name}.linear1"), WIDTH, HIDDEN);
        let hidden = self.gelu(&hidden);
        let made = self.layer(&hidden, &format!("{name}.linear2"), HIDDEN, WIDTH);
        let scale = self.weight(&format!("{name}.gamma_2.scale"), &[1, WIDTH]);
        let made = self.scale(&made, &scale);
        let whole = self.add(&whole, &made);

        // The last norm is one over all tokens.
        let whole = self.reshape(&whole, &[1, 1, count, WIDTH]);
        let even = self.even(&whole, 1);
        let even = self.reshape(&even, &[count, WIDTH]);
        let scale = self.weight(&format!("{name}.norm_out.weight"), &[1, WIDTH]);
        let shift = self.weight(&format!("{name}.norm_out.bias"), &[1, WIDTH]);
        let scaled = self.scale(&even, &scale);
        Tokens {
            value: self.add(&scaled, &shift),
            count,
        }
    }

    fn save(&self, out: &mut impl Write) -> std::io::Result<()> {
        let mut graph = self.nodes.clone();
        bytes(&mut graph, field::GRAPH_NAME, b"htdemucs");
        for (field, name, shape) in &self.ends {
            let mut sizes = Vec::new();
            for size in shape {
                let mut one = Vec::new();
                number(&mut one, 1, *size as u64);
                bytes(&mut sizes, 1, &one);
            }
            let mut kind = Vec::new();
            number(&mut kind, 1, self.outside);
            bytes(&mut kind, 2, &sizes);
            let mut wrapped = Vec::new();
            bytes(&mut wrapped, 1, &kind);
            let mut value = Vec::new();
            bytes(&mut value, 1, name.as_bytes());
            bytes(&mut value, 2, &wrapped);
            bytes(&mut graph, *field, &value);
        }
        // The heads come first, because the size of the graph stands before it.
        let widen = self.precision == Precision::Full;
        let mut heads = Vec::with_capacity(self.tensors.len());
        for tensor in &self.tensors {
            let size = match &tensor.data {
                Data::Model(place) => place.len() << u32::from(widen),
                Data::Ready(data) => data.len(),
            };
            let mut inner = tensor.head.clone();
            header(&mut inner, field::TENSOR_DATA, size);
            let mut head = Vec::new();
            header(&mut head, field::GRAPH_TENSOR, inner.len() + size);
            head.extend_from_slice(&inner);
            heads.push((head, size));
        }
        let size = graph.len()
            + heads
                .iter()
                .map(|(head, size)| head.len() + size)
                .sum::<usize>();

        let mut model = Vec::new();
        number(&mut model, field::MODEL_IR, 7);
        bytes(&mut model, field::MODEL_PRODUCER, b"mornye-stems");
        for (domain, version) in [("", 12), ("com.microsoft", 1)] {
            let mut opset = Vec::new();
            bytes(&mut opset, field::OPSET_DOMAIN, domain.as_bytes());
            number(&mut opset, field::OPSET_VERSION, version);
            bytes(&mut model, field::MODEL_OPSET, &opset);
        }
        header(&mut model, field::MODEL_GRAPH, size);
        out.write_all(&model)?;
        out.write_all(&graph)?;
        for (tensor, (head, _)) in self.tensors.iter().zip(&heads) {
            out.write_all(head)?;
            match &tensor.data {
                Data::Ready(data) => out.write_all(data)?,
                Data::Model(place) if widen => {
                    for value in self.weights.numbers(place.clone()) {
                        out.write_all(&value.to_le_bytes())?;
                    }
                }
                Data::Model(place) => out.write_all(self.weights.bytes(place.clone()))?,
            }
        }
        Ok(())
    }
}

/// How a convolution walks.
struct Steps {
    stride: [usize; 2],
    spread: [usize; 2],
    /// Before the rows and the time, then after them.
    pads: [usize; 4],
    back: bool,
}

impl Default for Steps {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            spread: [1, 1],
            pads: [0; 4],
            back: false,
        }
    }
}

/// How many tokens listen to the others at once.
const PIECE: usize = 336;

struct Tokens {
    value: Value,
    count: usize,
}

pub const SPECTRUM: &str = "spectrum";
pub const SOUND: &str = "sound";
pub const SPECTRUM_OUT: &str = "spectrum_out";
pub const SOUND_OUT: &str = "sound_out";
pub const SPECTRUM_SHAPE: [usize; 4] = [1, PARTS, BINS, FRAMES];
pub const SOUND_SHAPE: [usize; 4] = [1, 2, 1, SEGMENT];
pub const SPECTRUM_OUT_SHAPE: [usize; 4] = [1, SOURCES * PARTS, BINS, FRAMES];
pub const SOUND_OUT_SHAPE: [usize; 4] = [1, SOURCES * 2, 1, SEGMENT];

/// The two branches differ in what they walk along: the spectrum along its
/// rows, the sound along its time.
#[derive(Clone, Copy)]
struct Branch {
    prefix: &'static str,
    sound: bool,
    /// Without a ConvTranspose, in which the Hexagon NPU loses most digits.
    exact: bool,
}

impl Branch {
    fn kernel(self, size: usize) -> [usize; 2] {
        if self.sound { [1, size] } else { [size, 1] }
    }

    fn pads(self, before: usize, after: usize) -> [usize; 4] {
        if self.sound {
            [0, before, 0, after]
        } else {
            [before, 0, after, 0]
        }
    }

    fn encode(
        self,
        graph: &mut Graph,
        from: &str,
        index: usize,
        rows: usize,
        time: usize,
    ) -> Value {
        let name = format!("{}encoder.{index}", self.prefix);
        let channels = CHANNELS[index];
        let inputs = match index {
            0 if self.sound => 2,
            0 => PARTS,
            _ => CHANNELS[index - 1],
        };
        let [high, wide] = self.kernel(KERNEL);
        // The sound is filled up so that no sample is left over.
        let along = if self.sound { time } else { rows };
        let after = STRIDE * (along.div_ceil(STRIDE) - 1) + KERNEL - PAD - along;
        let steps = Steps {
            stride: self.kernel(STRIDE),
            pads: self.pads(PAD, after),
            ..Steps::default()
        };
        let shape = [channels, inputs, high, wide];
        let made = graph.convolve(from, &format!("{name}.conv"), shape, &steps);
        let made = graph.gelu(&made);
        let rows = if self.sound { 1 } else { rows / STRIDE };
        let made = graph.residual(made, &name, channels, rows);
        let shape = [2 * channels, channels, 1, 1];
        let made = graph.convolve(&made, &format!("{name}.rewrite"), shape, &Steps::default());
        graph.gate(&made)
    }

    fn decode(
        self,
        graph: &mut Graph,
        from: &str,
        skip: &str,
        level: usize,
        rows: usize,
        times: [usize; 2],
    ) -> Value {
        let name = format!("{}decoder.{}", self.prefix, LAYERS - 1 - level);
        let channels = CHANNELS[level];
        let outputs = match level {
            0 if self.sound => SOURCES * 2,
            0 => SOURCES * PARTS,
            _ => CHANNELS[level - 1],
        };
        let whole = graph.add(from, skip);
        let (high, pads) = if self.sound {
            (1, [0, 1, 0, 1])
        } else {
            (3, [1; 4])
        };
        let steps = Steps {
            pads,
            ..Steps::default()
        };
        let shape = [2 * channels, channels, high, 3];
        let made = graph.convolve(&whole, &format!("{name}.rewrite"), shape, &steps);
        let made = graph.gate(&made);
        let made = graph.residual(made, &name, channels, rows);
        let name = format!("{name}.conv_tr");
        let made = if self.sound {
            graph.lengthen(&made, &name, [channels, outputs], times)
        } else if self.exact {
            graph.heighten(&made, &name, [channels, outputs], rows)
        } else {
            let steps = Steps {
                stride: [STRIDE, 1],
                pads: [PAD, 0, PAD, 0],
                back: true,
                ..Steps::default()
            };
            graph.convolve(&made, &name, [channels, outputs, KERNEL, 1], &steps)
        };
        if level == 0 { made } else { graph.gelu(&made) }
    }
}

/// Turns the low pictures into tokens, frame by frame, that know their place.
fn meet(graph: &mut Graph, from: &str, end: &str, places: &[f32]) -> Tokens {
    let bottom = CHANNELS[LAYERS - 1];
    let count = places.len() / WIDTH;
    let tokens = graph.turn(from, [0, 3, 2, 1]);
    let tokens = graph.reshape(&tokens, &[count, bottom]);
    let tokens = graph.layer(&tokens, &format!("channel_upsampler{end}"), bottom, WIDTH);
    let tokens = graph.token_norm(&tokens, &format!("crosstransformer.norm_in{end}"));
    let places = graph.floats(&[count, WIDTH], places);
    Tokens {
        value: graph.add(&tokens, &places),
        count,
    }
}

/// Tells every row of the spectrum how high it lies.
fn pitch(graph: &mut Graph, rows: &str) -> Value {
    let (channels, count) = (CHANNELS[0], BINS / STRIDE);
    let table = graph.weights.get("freq_emb.embedding.weight");
    let pitch: Vec<f32> = (0..channels * count)
        .map(|at| table[at % count * channels + at / count] * PITCH)
        .collect();
    let pitch = graph.floats(&[1, channels, count, 1], &pitch);
    graph.add(rows, &pitch)
}

fn part(graph: &mut Graph, tokens: &Tokens, end: &str, rows: usize) -> Value {
    let bottom = CHANNELS[LAYERS - 1];
    let name = format!("channel_downsampler{end}");
    let low = graph.layer(&tokens.value, &name, WIDTH, bottom);
    let low = graph.reshape(&low, &[1, tokens.count / rows, rows, bottom]);
    graph.turn(&low, [0, 3, 2, 1])
}

fn build(graph: &mut Graph) {
    for (field, name, shape) in [
        (field::GRAPH_INPUT, SPECTRUM, SPECTRUM_SHAPE),
        (field::GRAPH_INPUT, SOUND, SOUND_SHAPE),
        (field::GRAPH_OUTPUT, SPECTRUM_OUT, SPECTRUM_OUT_SHAPE),
        (field::GRAPH_OUTPUT, SOUND_OUT, SOUND_OUT_SHAPE),
    ] {
        graph.ends.push((field, name.to_owned(), shape));
    }
    let kind = [Int("to", graph.float() as i64)];
    let mut rows = graph.node("Cast", &[SPECTRUM], &kind);
    let mut sound = graph.node("Cast", &[SOUND], &kind);
    let high = Branch {
        prefix: "",
        sound: false,
        exact: false,
    };
    let wave = Branch {
        prefix: "t",
        sound: true,
        exact: true,
    };
    let times: [usize; LAYERS + 1] =
        std::array::from_fn(|index| SEGMENT.div_ceil(STRIDE.pow(index as u32)));
    let counts: [usize; LAYERS + 1] = std::array::from_fn(|index| BINS / STRIDE.pow(index as u32));
    let mut skips = Vec::new();
    for index in 0..LAYERS {
        sound = wave.encode(graph, &sound, index, 1, times[index]);
        rows = high.encode(graph, &rows, index, counts[index], FRAMES);
        if index == 0 {
            rows = pitch(graph, &rows);
        }
        skips.push((rows.clone(), sound.clone()));
    }

    let mut tones = meet(graph, &rows, "", &spectrum_places());
    let mut waves = meet(graph, &sound, "_t", &sound_places(times[LAYERS]));
    for index in 0..DEPTH {
        let crossed = index % 2 == 1;
        let name = |branch| format!("crosstransformer.{branch}.{index}");
        let next = graph.listen(&tones, crossed.then_some(&waves), &name("layers"));
        waves = graph.listen(&waves, crossed.then_some(&tones), &name("layers_t"));
        tones = next;
    }
    rows = part(graph, &tones, "", LOW_ROWS);
    sound = part(graph, &waves, "_t", 1);

    for (level, (row_skip, sound_skip)) in skips.iter().enumerate().rev() {
        let ends = [times[level + 1], times[level]];
        rows = high.decode(graph, &rows, row_skip, level, counts[level + 1], ends);
        sound = wave.decode(graph, &sound, sound_skip, level, 1, ends);
    }
    let kind = [Int("to", FLOAT as i64)];
    graph.node_to("Cast", &[&rows], &[SPECTRUM_OUT], &kind);
    graph.node_to("Cast", &[&sound], &[SOUND_OUT], &kind);
}

mod neural;
pub use neural::{Folded, Stage, write_stage};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::widen;

    #[test]
    fn every_half_survives_and_others_go_to_the_nearest() {
        for bits in (0..=u16::MAX).filter(|bits| bits & 0x7c00 != 0x7c00) {
            assert_eq!(narrow(widen(bits)), bits);
        }
        assert_eq!(widen(narrow(0.1)), 0.099_975_586);
        assert_eq!(narrow(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(narrow(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(narrow(65_519.0), 0x7bff);
        assert_eq!(narrow(1e9), 0x7c00);
    }
}
