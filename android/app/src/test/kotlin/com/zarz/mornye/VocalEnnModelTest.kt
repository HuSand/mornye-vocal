package com.zarz.mornye

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VocalEnnModelTest {
    @Test
    fun swappingTwiceGivesTheSamePlanes() {
        val source = FloatArray(2 * 3 * 5) { it.toFloat() }
        val swapped = FloatArray(source.size)
        val back = FloatArray(source.size)
        swapLastAxes(source, swapped, 2, 3, 5)
        // Plane 1, row 2, column 4 lands at column 2, row 4.
        assertEquals(source[15 + 2 * 5 + 4], swapped[15 + 4 * 3 + 2])
        swapLastAxes(swapped, back, 2, 5, 3)
        assertArrayEquals(source, back, 0f)
    }

    @Test
    fun rewritesTheMdxPattern() {
        val rewritten = VocalEnnModel.rewrite(tinyModel())
        assertNotNull(rewritten)
        val graph = Proto.parse(Proto.parse(rewritten!!).single { it.number == 7 }.bytes())
        val ops = graph.filter { it.number == 1 }.map { node -> Proto.parse(node.bytes()).single { it.number == 4 }.string() }
        assertTrue("no Transpose left: $ops", "Transpose" !in ops)
        assertTrue("no ConvTranspose left: $ops", "ConvTranspose" !in ops)
        assertEquals(listOf("Conv", "Relu", "Reshape", "MatMul", "Reshape", "Conv", "DepthToSpace", "Conv"), ops)
        assertEquals(listOf(1L, 4L, 6L, 8L), dims(graph.single { it.number == 11 }.bytes()))
        assertEquals(listOf(1L, 4L, 12L, 16L), dims(graph.single { it.number == 12 }.bytes()))
        assertTrue(graph.none { it.number == 13 })
    }

    @Test
    fun refusesOtherModels() {
        assertNull(VocalEnnModel.rewrite(tinyModel(extraOp = "Softmax")))
    }

    /** Rewrites the real model when `vocal.model` names it, into `vocal.model.out`. */
    @Test
    fun rewritesARealModel() {
        val path = System.getProperty("vocal.model") ?: System.getenv("VOCAL_MODEL")
            ?: File(PC_MODEL).takeIf { it.isFile }?.path ?: return
        val out = File(System.getProperty("vocal.model.out") ?: System.getenv("VOCAL_MODEL_OUT") ?: "${path.removeSuffix(".onnx")}.enn.onnx")
        assertTrue(VocalEnnModel.rewrite(File(path), out))
        println("rewrote $path into $out (${out.length()} bytes)")
    }

    private companion object {
        /** Where the PC's test container finds a model to test. */
        const val PC_MODEL = "/out/vocal-test/light.onnx"
    }

    private fun dims(value: ByteArray): List<Long> {
        val type = Proto.parse(value).single { it.number == 2 }.bytes()
        val tensor = Proto.parse(type).single { it.number == 1 }.bytes()
        val shape = Proto.parse(tensor).single { it.number == 2 }.bytes()
        return Proto.parse(shape).map { dim -> Proto.parse(dim.bytes()).single { it.number == 1 }.varint }
    }

    /** input [B,4,8,6] -> Conv1x1 -> Relu -> Transpose -> MatMul(6->6) -> ConvTranspose 2x2/2 -> Transpose -> Conv1x1 -> [B,4,16,12]. */
    private fun tinyModel(extraOp: String? = null): ByteArray {
        val graph = Proto.Writer()
        fun node(op: String, inputs: List<String>, output: String, ints: Map<String, List<Long>> = emptyMap()) {
            val n = Proto.Writer()
            inputs.forEach { n.string(1, it) }
            n.string(2, output)
            n.string(3, output)
            n.string(4, op)
            for ((name, values) in ints) {
                val a = Proto.Writer()
                a.string(1, name)
                values.forEach { a.varint(8, it) }
                a.varint(20, 7)
                n.bytes(5, a.toByteArray())
            }
            graph.bytes(1, n.toByteArray())
        }
        node("Conv", listOf("input", "w1"), "c1", mapOf("kernel_shape" to listOf(1L, 1L)))
        node("Relu", listOf("c1"), "r1")
        node("Transpose", listOf("r1"), "t1", mapOf("perm" to listOf(0L, 1L, 3L, 2L)))
        node("MatMul", listOf("t1", "m"), "mm")
        if (extraOp != null) node(extraOp, listOf("mm"), "mm2")
        node(
            "ConvTranspose",
            listOf(if (extraOp != null) "mm2" else "mm", "wt"),
            "up",
            mapOf("kernel_shape" to listOf(2L, 2L), "strides" to listOf(2L, 2L)),
        )
        node("Transpose", listOf("up"), "t2", mapOf("perm" to listOf(0L, 1L, 3L, 2L)))
        node("Conv", listOf("t2", "w2"), "output", mapOf("kernel_shape" to listOf(1L, 1L)))
        graph.bytes(5, floatTensor("w1", listOf(8, 4, 1, 1)))
        graph.bytes(5, floatTensor("m", listOf(8, 8)))
        graph.bytes(5, floatTensor("wt", listOf(8, 8, 2, 2)))
        graph.bytes(5, floatTensor("w2", listOf(4, 8, 1, 1)))
        graph.bytes(11, value("input", listOf(null, 4, 8, 6)))
        graph.bytes(12, value("output", listOf(null, 4, 16, 12)))
        graph.bytes(13, value("r1", listOf(null, 8, 8, 6)))
        val model = Proto.Writer()
        model.varint(1, 8)
        model.bytes(7, graph.toByteArray())
        return model.toByteArray()
    }

    private fun floatTensor(name: String, dims: List<Long>): ByteArray {
        val count = dims.reduce(Long::times).toInt()
        val raw = ByteBuffer.allocate(4 * count).order(ByteOrder.LITTLE_ENDIAN)
        repeat(count) { raw.putFloat(it * 0.01f) }
        val t = Proto.Writer()
        dims.forEach { t.varint(1, it) }
        t.varint(2, 1)
        t.string(8, name)
        t.bytes(9, raw.array())
        return t.toByteArray()
    }

    private fun value(name: String, dims: List<Long?>): ByteArray {
        val shape = Proto.Writer()
        for (dim in dims) {
            val d = Proto.Writer()
            if (dim == null) d.string(2, "batch_size") else d.varint(1, dim)
            shape.bytes(1, d.toByteArray())
        }
        val tensor = Proto.Writer().apply {
            varint(1, 1)
            bytes(2, shape.toByteArray())
        }
        val type = Proto.Writer().apply { bytes(1, tensor.toByteArray()) }
        return Proto.Writer().apply {
            string(1, name)
            bytes(2, type.toByteArray())
        }.toByteArray()
    }
}
