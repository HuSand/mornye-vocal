package com.zarz.mornye

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Rewrites an MDX-Net vocal model so Samsung's NNAPI driver (ENN, on
 * Exynos) takes all of it on the NPU. ENN refuses ONNX Runtime's NHWC layout
 * (the session asks for NCHW) and every TRANSPOSE; ONNX Runtime's NNAPI layer
 * refuses 4D MatMul and ConvTranspose. Each piece it refuses runs the whole
 * model on NNAPI's slow reference CPU instead.
 *
 * The rewrite gives the same output:
 * - the batch is fixed at 1;
 * - a 4D x 2D MatMul becomes Reshape to 2D, MatMul, Reshape back;
 * - a ConvTranspose 2x2 with stride 2 becomes a 1x1 Conv to four times the
 *   channels and DepthToSpace(2);
 * - the two Transposes of the last two axes, which sit between the model's
 *   ends and 1x1 convolutions, are dropped: the input and output then have
 *   their last two axes swapped ([swapLastAxes] does it on the CPU).
 *
 * Reads and writes the ONNX protobuf directly, with no library. A model that
 * does not look like this is refused ([rewrite] returns false), and the NPU
 * is then not used for it.
 */
internal object VocalEnnModel {
    /** Raised when the rewrite changes, so kept rewrites are made again. */
    const val VERSION = 1

    /** Writes [source]'s rewrite into [target]; false when [source] does not look like an MDX-Net model. */
    fun rewrite(source: File, target: File): Boolean {
        val temporary = File(target.path + ".tmp")
        try {
            java.io.RandomAccessFile(source, "r").use { input ->
                // Mapped, not read: the model stays out of the Java heap.
                val mapped = input.channel.map(java.nio.channels.FileChannel.MapMode.READ_ONLY, 0, input.length())
                val writer = rewrite(mapped, input.length().toInt()) ?: return false
                java.io.FileOutputStream(temporary).use { output -> writer.writeTo(output.channel) }
            }
            if (!temporary.renameTo(target)) throw IOException("Could not keep the rewritten vocal model")
            return true
        } finally {
            temporary.delete()
        }
    }

    fun rewrite(model: ByteArray): ByteArray? = rewrite(ByteBuffer.wrap(model), model.size)?.toByteArray()

    private fun rewrite(model: ByteBuffer, size: Int): Proto.Writer? {
        val top = Proto.parse(model, 0, size)
        val graphField = top.singleOrNull { it.number == MODEL_GRAPH } ?: return null
        val graph = rewriteGraph(graphField) ?: return null
        val out = Proto.Writer()
        for (field in top) if (field.number == MODEL_GRAPH) out.message(MODEL_GRAPH, graph) else out.raw(field)
        return out
    }

    private class Node(
        val inputs: MutableList<String>,
        val outputs: List<String>,
        val op: String,
        val ints: Map<String, LongArray>,
        val attributes: Set<String>,
        val raw: List<Proto.Field>?,
    )

    private class Tensor(val name: String, val dims: LongArray, val type: Int, private val data: Proto.Field?) {
        /** Decoded only for the few weights the rewrite changes. */
        val floats: FloatArray? by lazy { data?.floats() }
    }

    private fun rewriteGraph(graph: Proto.Field): Proto.Writer? {
        val fields = graph.parse()
        val nodes = fields.filter { it.number == GRAPH_NODE }.map { parseNode(it) ?: return null }.toMutableList()
        val initializers = fields.filter { it.number == GRAPH_INITIALIZER }.associate { field ->
            val tensor = parseTensor(field) ?: return null
            tensor.name to tensor
        }
        val inputFields = fields.filter { it.number == GRAPH_INPUT }
        val outputFields = fields.filter { it.number == GRAPH_OUTPUT }
        val inputs = inputFields.map { parseValue(it) ?: return null }.filter { it.first !in initializers }
        val outputs = outputFields.map { parseValue(it) ?: return null }
        if (inputs.size != 1 || outputs.size != 1) return null
        val inputName = inputs[0].first
        val outputName = outputs[0].first
        val inputShape = inputs[0].second.copyOf().also { it[0] = 1 }
        if (inputShape.size != 4) return null

        val shapes = inferShapes(nodes, initializers, inputName, inputShape) ?: return null
        val added = mutableListOf<ByteArray>()
        val rewritten = mutableListOf<Node>()
        var counter = 0

        for (node in nodes) {
            val a = shapes[node.inputs.getOrNull(0)]
            val b = initializers[node.inputs.getOrNull(1)]
            when {
                node.op == "MatMul" && a != null && a.size == 4 && b != null && b.dims.size == 2 -> {
                    val k = counter++
                    val flat = "enn_flat_$k"
                    val product = "enn_mm_$k"
                    val shape2 = "enn_shape2_$k"
                    val shape4 = "enn_shape4_$k"
                    added += int64Tensor(shape2, longArrayOf(a[0] * a[1] * a[2], b.dims[0]))
                    added += int64Tensor(shape4, longArrayOf(a[0], a[1], a[2], b.dims[1]))
                    rewritten += newNode("Reshape", listOf(node.inputs[0], shape2), listOf(flat))
                    rewritten += newNode("MatMul", listOf(flat, node.inputs[1]), listOf(product))
                    rewritten += newNode("Reshape", listOf(product, shape4), listOf(node.outputs[0]))
                }
                node.op == "ConvTranspose" -> {
                    val weight = b ?: return null
                    val floats = weight.floats ?: return null
                    if (!node.isPlainUpsampler() || weight.dims.size != 4 || weight.dims[2] != 2L || weight.dims[3] != 2L) return null
                    val k = counter++
                    val cin = weight.dims[0].toInt()
                    val cout = weight.dims[1].toInt()
                    // Conv weight [(a * 2 + b) * Cout + co, ci] = ConvTranspose weight [ci, co, a, b].
                    val conv = FloatArray(floats.size)
                    for (ci in 0 until cin) for (co in 0 until cout) for (y in 0 until 2) for (x in 0 until 2) {
                        conv[((y * 2 + x) * cout + co) * cin + ci] = floats[((ci * cout + co) * 2 + y) * 2 + x]
                    }
                    val weightName = "enn_upw_$k"
                    added += floatTensor(weightName, longArrayOf(4L * cout, cin.toLong(), 1, 1), conv)
                    val convInputs = mutableListOf(node.inputs[0], weightName)
                    node.inputs.getOrNull(2)?.takeIf { it.isNotEmpty() }?.let { biasName ->
                        val bias = initializers[biasName]?.floats ?: return null
                        val tiled = FloatArray(4 * cout) { bias[it % cout] }
                        added += floatTensor("enn_upb_$k", longArrayOf(4L * cout), tiled)
                        convInputs += "enn_upb_$k"
                    }
                    val middle = "enn_up_$k"
                    rewritten += newNode("Conv", convInputs, listOf(middle), ints = mapOf("kernel_shape" to longArrayOf(1, 1)))
                    rewritten += newNode(
                        "DepthToSpace",
                        listOf(middle),
                        listOf(node.outputs[0]),
                        ints = mapOf("blocksize" to longArrayOf(2)),
                        strings = mapOf("mode" to "DCR"),
                    )
                }
                else -> rewritten += node
            }
        }
        if (!dropEdgeTransposes(rewritten, initializers, inputName, outputName)) return null

        val swapped = longArrayOf(inputShape[0], inputShape[1], inputShape[3], inputShape[2])
        val outputShape = shapes[outputName] ?: return null
        val swappedOut = longArrayOf(outputShape[0], outputShape[1], outputShape[3], outputShape[2])

        val out = Proto.Writer()
        for (node in rewritten) out.message(GRAPH_NODE, writeNode(node))
        for (field in fields) {
            when (field.number) {
                GRAPH_NODE, GRAPH_VALUE_INFO -> Unit
                GRAPH_INPUT -> {
                    val value = parseValue(field) ?: return null
                    if (value.first == inputName) out.bytes(GRAPH_INPUT, writeValue(inputName, value.third, swapped)) else out.raw(field)
                }
                GRAPH_OUTPUT -> {
                    val value = parseValue(field) ?: return null
                    out.bytes(GRAPH_OUTPUT, writeValue(outputName, value.third, swappedOut))
                }
                else -> out.raw(field)
            }
        }
        for (tensor in added) out.bytes(GRAPH_INITIALIZER, tensor)
        return out
    }

    private fun Node.isPlainUpsampler(): Boolean {
        val strides = ints["strides"]
        val pads = ints["pads"] ?: LongArray(0)
        val group = ints["group"]?.singleOrNull() ?: 1
        return strides != null && strides.contentEquals(longArrayOf(2, 2)) && pads.all { it == 0L } && group == 1L &&
            "output_padding" !in attributes && "output_shape" !in attributes && "auto_pad" !in attributes
    }

    /**
     * Drops the Transpose of the last two axes after the input and the one
     * before the output. Only spatially pointwise nodes (1x1 Conv, Relu,
     * BatchNormalization) may stand between them and the model's ends, and
     * nothing else may read what they pass along.
     */
    private fun dropEdgeTransposes(nodes: MutableList<Node>, initializers: Map<String, Tensor>, input: String, output: String): Boolean {
        val transposes = nodes.filter { it.op == "Transpose" }
        if (transposes.size != 2 || transposes.any { !(it.ints["perm"] ?: return false).contentEquals(longArrayOf(0, 1, 3, 2)) }) return false
        fun consumers(name: String) = nodes.filter { name in it.inputs }
        fun pointwise(node: Node) = when (node.op) {
            "Relu", "BatchNormalization" -> true
            "Conv" -> initializers[node.inputs.getOrNull(1)]?.dims?.let { it.size == 4 && it[2] == 1L && it[3] == 1L } == true &&
                (node.ints["strides"] ?: longArrayOf(1, 1)).all { it == 1L } && (node.ints["pads"] ?: LongArray(0)).all { it == 0L }
            else -> false
        }
        // From the input forwards to the first Transpose.
        var name = input
        var first: Node? = null
        while (first == null) {
            val next = consumers(name).singleOrNull() ?: return false
            if (next.op == "Transpose") first = next else if (pointwise(next) && next.outputs.size == 1) name = next.outputs[0] else return false
        }
        // From the output backwards to the last Transpose.
        name = output
        var last: Node? = null
        while (last == null) {
            val producer = nodes.singleOrNull { name in it.outputs } ?: return false
            if (producer.op == "Transpose") {
                last = producer
            } else {
                if (!pointwise(producer) || consumers(producer.inputs[0]).size != 1) return false
                name = producer.inputs[0]
            }
        }
        if (first === last) return false
        for (transpose in listOf(first, last)) {
            val from = transpose.inputs[0]
            val to = transpose.outputs[0]
            if (to == output) return false
            nodes.remove(transpose)
            for (node in nodes) for (i in node.inputs.indices) if (node.inputs[i] == to) node.inputs[i] = from
        }
        return true
    }

    /** The shapes of every tensor, for the few ops these models use; null on any other op. */
    private fun inferShapes(nodes: List<Node>, initializers: Map<String, Tensor>, input: String, inputShape: LongArray): Map<String, LongArray>? {
        val shapes = HashMap<String, LongArray>()
        shapes[input] = inputShape
        for (node in nodes) {
            val a = shapes[node.inputs.getOrNull(0)] ?: return null
            val out: LongArray = when (node.op) {
                "Relu", "BatchNormalization", "Sigmoid", "Tanh" -> a
                "Add", "Mul", "Sub" -> {
                    val b = shapes[node.inputs[1]] ?: initializers[node.inputs[1]]?.dims ?: return null
                    if (b.size == a.size && !b.contentEquals(a)) return null
                    a
                }
                "Transpose" -> {
                    val perm = node.ints["perm"] ?: return null
                    LongArray(a.size) { a[perm[it].toInt()] }
                }
                "MatMul" -> {
                    val b = initializers[node.inputs[1]]?.dims ?: return null
                    if (b.size != 2 || b[0] != a.last()) return null
                    a.copyOf().also { it[it.size - 1] = b[1] }
                }
                "Conv", "ConvTranspose" -> {
                    val w = initializers[node.inputs[1]]?.dims ?: return null
                    if (a.size != 4 || w.size != 4) return null
                    if ("auto_pad" in node.attributes) return null
                    val group = node.ints["group"]?.singleOrNull() ?: 1
                    val strides = node.ints["strides"] ?: longArrayOf(1, 1)
                    val dilations = node.ints["dilations"] ?: longArrayOf(1, 1)
                    val pads = node.ints["pads"] ?: longArrayOf(0, 0, 0, 0)
                    val result = LongArray(4)
                    result[0] = a[0]
                    if (node.op == "Conv") {
                        result[1] = w[0]
                        for (d in 0..1) result[2 + d] = (a[2 + d] + pads[d] + pads[d + 2] - dilations[d] * (w[2 + d] - 1) - 1) / strides[d] + 1
                    } else {
                        if ("output_padding" in node.attributes || "output_shape" in node.attributes) return null
                        result[1] = w[1] * group
                        for (d in 0..1) result[2 + d] = strides[d] * (a[2 + d] - 1) + dilations[d] * (w[2 + d] - 1) + 1 - pads[d] - pads[d + 2]
                    }
                    result
                }
                else -> return null
            }
            if (node.outputs.size != 1) return null
            shapes[node.outputs[0]] = out
        }
        return shapes
    }

    // ONNX protobuf field numbers.
    private const val MODEL_GRAPH = 7
    private const val GRAPH_NODE = 1
    private const val GRAPH_INITIALIZER = 5
    private const val GRAPH_INPUT = 11
    private const val GRAPH_OUTPUT = 12
    private const val GRAPH_VALUE_INFO = 13
    private const val NODE_INPUT = 1
    private const val NODE_OUTPUT = 2
    private const val NODE_NAME = 3
    private const val NODE_OP = 4
    private const val NODE_ATTRIBUTE = 5
    private const val ATTRIBUTE_NAME = 1
    private const val ATTRIBUTE_INT = 3
    private const val ATTRIBUTE_STRING = 4
    private const val ATTRIBUTE_INTS = 8
    private const val ATTRIBUTE_TYPE = 20
    private const val TENSOR_DIMS = 1
    private const val TENSOR_TYPE = 2
    private const val TENSOR_FLOATS = 4
    private const val TENSOR_NAME = 8
    private const val TENSOR_RAW = 9
    private const val TYPE_FLOAT = 1
    private const val TYPE_INT64 = 7

    private fun parseNode(node: Proto.Field): Node? {
        val fields = node.parse()
        val ints = HashMap<String, LongArray>()
        val names = HashSet<String>()
        for (attribute in fields.filter { it.number == NODE_ATTRIBUTE }) {
            val parts = attribute.parse()
            val name = parts.firstOrNull { it.number == ATTRIBUTE_NAME }?.string() ?: return null
            names += name
            val one = parts.firstOrNull { it.number == ATTRIBUTE_INT }
            val many = parts.filter { it.number == ATTRIBUTE_INTS }
            when {
                one != null -> ints[name] = longArrayOf(one.varint)
                many.isNotEmpty() -> ints[name] = many.flatMap { it.longs() }.toLongArray()
            }
        }
        return Node(
            inputs = fields.filter { it.number == NODE_INPUT }.map { it.string() }.toMutableList(),
            outputs = fields.filter { it.number == NODE_OUTPUT }.map { it.string() },
            op = fields.firstOrNull { it.number == NODE_OP }?.string() ?: return null,
            ints = ints,
            attributes = names,
            raw = fields,
        )
    }

    private fun newNode(op: String, inputs: List<String>, outputs: List<String>, ints: Map<String, LongArray> = emptyMap(), strings: Map<String, String> = emptyMap()): Node {
        val out = Proto.Writer()
        for (name in inputs) out.string(NODE_INPUT, name)
        for (name in outputs) out.string(NODE_OUTPUT, name)
        out.string(NODE_NAME, "enn_${outputs[0]}")
        out.string(NODE_OP, op)
        for ((name, values) in ints) {
            val attribute = Proto.Writer()
            attribute.string(ATTRIBUTE_NAME, name)
            if (values.size == 1 && name != "kernel_shape") {
                attribute.varint(ATTRIBUTE_INT, values[0])
                attribute.varint(ATTRIBUTE_TYPE, 2)
            } else {
                for (value in values) attribute.varint(ATTRIBUTE_INTS, value)
                attribute.varint(ATTRIBUTE_TYPE, 7)
            }
            out.bytes(NODE_ATTRIBUTE, attribute.toByteArray())
        }
        for ((name, value) in strings) {
            val attribute = Proto.Writer()
            attribute.string(ATTRIBUTE_NAME, name)
            attribute.bytes(ATTRIBUTE_STRING, value.toByteArray())
            attribute.varint(ATTRIBUTE_TYPE, 3)
            out.bytes(NODE_ATTRIBUTE, attribute.toByteArray())
        }
        return Node(inputs.toMutableList(), outputs, op, ints, ints.keys + strings.keys, Proto.parse(out.toByteArray()))
    }

    /** A node's fields with its (maybe rewired) inputs. */
    private fun writeNode(node: Node): Proto.Writer {
        val out = Proto.Writer()
        for (name in node.inputs) out.string(NODE_INPUT, name)
        for (field in node.raw.orEmpty()) if (field.number != NODE_INPUT) out.raw(field)
        return out
    }

    private fun parseTensor(tensor: Proto.Field): Tensor? {
        val fields = tensor.parse()
        val name = fields.firstOrNull { it.number == TENSOR_NAME }?.string() ?: return null
        val dims = fields.filter { it.number == TENSOR_DIMS }.flatMap { it.longs() }.toLongArray()
        val type = fields.firstOrNull { it.number == TENSOR_TYPE }?.varint?.toInt() ?: return null
        val data = if (type != TYPE_FLOAT) null else fields.firstOrNull { it.number == TENSOR_RAW }
            ?: fields.firstOrNull { it.number == TENSOR_FLOATS && it.wire == Proto.WIRE_BYTES }
        return Tensor(name, dims, type, data)
    }

    private fun int64Tensor(name: String, values: LongArray): ByteArray {
        val raw = ByteBuffer.allocate(8 * values.size).order(ByteOrder.LITTLE_ENDIAN)
        for (value in values) raw.putLong(value)
        return tensor(name, longArrayOf(values.size.toLong()), TYPE_INT64, raw.array())
    }

    private fun floatTensor(name: String, dims: LongArray, values: FloatArray): ByteArray {
        val raw = ByteBuffer.allocate(4 * values.size).order(ByteOrder.LITTLE_ENDIAN)
        for (value in values) raw.putFloat(value)
        return tensor(name, dims, TYPE_FLOAT, raw.array())
    }

    private fun tensor(name: String, dims: LongArray, type: Int, raw: ByteArray): ByteArray {
        val out = Proto.Writer()
        for (dim in dims) out.varint(TENSOR_DIMS, dim)
        out.varint(TENSOR_TYPE, type.toLong())
        out.string(TENSOR_NAME, name)
        out.bytes(TENSOR_RAW, raw)
        return out.toByteArray()
    }

    /** A graph input or output: its name, dims (a free dim as 1) and element type. */
    private fun parseValue(value: Proto.Field): Triple<String, LongArray, Long>? {
        val fields = value.parse()
        val name = fields.firstOrNull { it.number == 1 }?.string() ?: return null
        val type = fields.firstOrNull { it.number == 2 } ?: return Triple(name, LongArray(0), 0)
        val tensorType = type.parse().firstOrNull { it.number == 1 } ?: return Triple(name, LongArray(0), 0)
        val parts = tensorType.parse()
        val elementType = parts.firstOrNull { it.number == 1 }?.varint ?: 0
        val shape = parts.firstOrNull { it.number == 2 }
        val dims = shape?.parse()?.filter { it.number == 1 }?.map { dim ->
            dim.parse().firstOrNull { it.number == 1 }?.varint ?: 1L
        }.orEmpty().toLongArray()
        return Triple(name, dims, elementType)
    }

    private fun writeValue(name: String, elementType: Long, dims: LongArray): ByteArray {
        val shape = Proto.Writer()
        for (dim in dims) shape.bytes(1, Proto.Writer().apply { varint(1, dim) }.toByteArray())
        val tensorType = Proto.Writer().apply {
            varint(1, elementType)
            bytes(2, shape.toByteArray())
        }
        val type = Proto.Writer().apply { bytes(1, tensorType.toByteArray()) }
        return Proto.Writer().apply {
            string(1, name)
            bytes(2, type.toByteArray())
        }.toByteArray()
    }
}

/**
 * Just enough protobuf to read and write ONNX files. Reads from a
 * [ByteBuffer] (a memory-mapped model stays out of the Java heap) and
 * writes big fields as slices of it, without copying them.
 */
internal object Proto {
    class Field(val number: Int, val wire: Int, val varint: Long, private val data: ByteBuffer, val start: Int, val end: Int) {
        val length get() = end - start

        fun parse(): List<Field> = parse(data, start, end)

        fun bytes(): ByteArray = ByteArray(length).also { data.duplicate().apply { position(start) }.get(it) }

        fun string(): String = String(bytes(), Charsets.UTF_8)

        /** A repeated int64, packed or not. */
        fun longs(): List<Long> {
            if (wire == WIRE_VARINT) return listOf(varint)
            val values = mutableListOf<Long>()
            var i = start
            while (i < end) {
                val (value, next) = readVarint(data, i, end)
                values += value
                i = next
            }
            return values
        }

        /** Packed little-endian floats (raw_data or float_data). */
        fun floats(): FloatArray {
            if (wire == WIRE_FIXED32) return floatArrayOf(java.lang.Float.intBitsToFloat(varint.toInt()))
            val buffer = data.duplicate().order(ByteOrder.LITTLE_ENDIAN)
            return FloatArray(length / 4) { buffer.getFloat(start + 4 * it) }
        }

        fun writeTo(channel: java.nio.channels.WritableByteChannel) {
            val slice = data.duplicate()
            slice.limit(end).position(start)
            while (slice.hasRemaining()) channel.write(slice)
        }
    }

    const val WIRE_VARINT = 0
    const val WIRE_FIXED64 = 1
    const val WIRE_BYTES = 2
    const val WIRE_FIXED32 = 5

    fun parse(data: ByteArray): List<Field> = parse(ByteBuffer.wrap(data), 0, data.size)

    fun parse(data: ByteBuffer, from: Int, to: Int): List<Field> {
        val fields = mutableListOf<Field>()
        var i = from
        while (i < to) {
            val (key, afterKey) = readVarint(data, i, to)
            i = afterKey
            val number = (key ushr 3).toInt()
            when (val wire = (key and 7).toInt()) {
                WIRE_VARINT -> {
                    val (value, next) = readVarint(data, i, to)
                    fields += Field(number, wire, value, data, i, next)
                    i = next
                }
                WIRE_FIXED64 -> {
                    if (i + 8 > to) throw IOException("Broken protobuf")
                    fields += Field(number, wire, data.duplicate().order(ByteOrder.LITTLE_ENDIAN).getLong(i), data, i, i + 8)
                    i += 8
                }
                WIRE_BYTES -> {
                    val (length, next) = readVarint(data, i, to)
                    if (length < 0 || next + length > to) throw IOException("Broken protobuf")
                    val end = next + length.toInt()
                    fields += Field(number, wire, length, data, next, end)
                    i = end
                }
                WIRE_FIXED32 -> {
                    if (i + 4 > to) throw IOException("Broken protobuf")
                    fields += Field(number, wire, data.duplicate().order(ByteOrder.LITTLE_ENDIAN).getInt(i).toLong(), data, i, i + 4)
                    i += 4
                }
                else -> throw IOException("Unsupported protobuf wire type $wire")
            }
        }
        return fields
    }

    private fun readVarint(data: ByteBuffer, from: Int, to: Int): Pair<Long, Int> {
        var result = 0L
        var shift = 0
        var i = from
        while (true) {
            if (i >= to || shift > 63) throw IOException("Broken protobuf")
            val b = data.get(i++).toInt()
            result = result or ((b and 0x7f).toLong() shl shift)
            if (b and 0x80 == 0) return result to i
            shift += 7
        }
    }

    /** Builds a message from small bytes and slices of the source, written out in one go. */
    class Writer {
        private val parts = ArrayList<Any>()
        private var small = ByteArrayOutputStream()

        /** The encoded size so far. */
        var size = 0L
            private set

        private fun flushSmall() {
            if (small.size() > 0) {
                parts += small.toByteArray()
                small = ByteArrayOutputStream()
            }
        }

        private fun rawVarint(value: Long) {
            var v = value
            while (v and 0x7fL.inv() != 0L) {
                small.write(((v and 0x7f) or 0x80).toInt())
                size++
                v = v ushr 7
            }
            small.write(v.toInt())
            size++
        }

        private fun key(number: Int, wire: Int) = rawVarint((number.toLong() shl 3) or wire.toLong())

        fun varint(number: Int, value: Long) {
            key(number, WIRE_VARINT)
            rawVarint(value)
        }

        fun bytes(number: Int, value: ByteArray) {
            key(number, WIRE_BYTES)
            rawVarint(value.size.toLong())
            if (value.size > 4096) {
                flushSmall()
                parts += value
            } else {
                small.write(value)
            }
            size += value.size
        }

        fun string(number: Int, value: String) = bytes(number, value.toByteArray(Charsets.UTF_8))

        /** [message] as a field of this one. */
        fun message(number: Int, message: Writer) {
            key(number, WIRE_BYTES)
            rawVarint(message.size)
            flushSmall()
            message.flushSmall()
            parts.addAll(message.parts)
            size += message.size
        }

        /** Copies [field] as it was read, a slice of the source for bytes. */
        fun raw(field: Field) {
            when (field.wire) {
                WIRE_BYTES -> {
                    key(field.number, WIRE_BYTES)
                    rawVarint(field.length.toLong())
                    if (field.length > 4096) {
                        flushSmall()
                        parts += field
                    } else {
                        small.write(field.bytes())
                    }
                    size += field.length
                }
                WIRE_VARINT -> varint(field.number, field.varint)
                WIRE_FIXED32 -> {
                    key(field.number, WIRE_FIXED32)
                    small.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(field.varint.toInt()).array())
                    size += 4
                }
                WIRE_FIXED64 -> {
                    key(field.number, WIRE_FIXED64)
                    small.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(field.varint).array())
                    size += 8
                }
            }
        }

        fun writeTo(channel: java.nio.channels.WritableByteChannel) {
            flushSmall()
            for (part in parts) {
                when (part) {
                    is ByteArray -> {
                        val buffer = ByteBuffer.wrap(part)
                        while (buffer.hasRemaining()) channel.write(buffer)
                    }
                    is Field -> part.writeTo(channel)
                }
            }
        }

        fun toByteArray(): ByteArray {
            val out = ByteArrayOutputStream()
            writeTo(java.nio.channels.Channels.newChannel(out))
            return out.toByteArray()
        }
    }
}

/**
 * Copies [source], [channels] planes of [rows] x [columns], into [target]
 * with each plane's two axes swapped.
 */
internal fun swapLastAxes(source: FloatArray, target: FloatArray, channels: Int, rows: Int, columns: Int) {
    val plane = rows * columns
    for (c in 0 until channels) {
        val base = c * plane
        for (r in 0 until rows) {
            val from = base + r * columns
            for (col in 0 until columns) target[base + col * rows + r] = source[from + col]
        }
    }
}
