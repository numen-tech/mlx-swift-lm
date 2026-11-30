// Copyright © 2026 Apple Inc.
//
// `residualRMSNorm` folds a residual add into the RMSNorm that reads it
// (numen-tech/gemma4-qat#2178 item 2c). It must be bit-identical to the two ops
// it replaces, in both of mlx's rms kernels (single row up to 4096, looped
// above), and a Qwen 3.5 model with the fold on must produce the same logits
// bit for bit on the prefill, compiled decode and verify paths.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXVLM

final class ResidualRMSNormTests: XCTestCase {

    private func bits(_ a: MLXArray) -> MLXArray {
        switch a.dtype {
        case .float32: a.view(dtype: .uint32)
        default: a.view(dtype: .uint16)
        }
    }

    private func assertBitEqual(
        _ a: MLXArray, _ b: MLXArray, _ message: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.dtype, b.dtype, message, file: file, line: line)
        XCTAssertEqual(a.shape, b.shape, message, file: file, line: line)
        XCTAssertTrue(
            MLX.arrayEqual(bits(a), bits(b)).item(Bool.self), message, file: file, line: line)
    }

    /// Widths on both sides of mlx's looped limit (4096), and widths that are not a multiple of
    /// the four reads per thread.
    func testMatchesAddThenRMSNormBitForBit() {
        let widths = [32, 30, 2048, 4096, 4098, 5120, 5122, 17408]
        let rows = [1, 3, 37]
        for dtype in [DType.float16, .bfloat16, .float32] {
            for width in widths {
                for n in rows {
                    let key = MLXRandom.key(UInt64(width * 100 + n))
                    let k = MLXRandom.split(key: key, into: 3)
                    // A residual stream larger than its update, as in a decoder.
                    let x = (MLXRandom.normal([1, n, width], key: k[0]) * 8).asType(dtype)
                    let r = MLXRandom.normal([1, n, width], key: k[1]).asType(dtype)
                    let w = (1 + 0.1 * MLXRandom.normal([width], key: k[2])).asType(dtype)
                    let h = x + r
                    let expected = MLXFast.rmsNorm(h, weight: w, eps: 1e-6)
                    let (sum, normed) = residualRMSNorm(x, r, weight: w, eps: 1e-6)
                    let label = "\(dtype) width \(width) rows \(n)"
                    assertBitEqual(sum, h, "sum, " + label)
                    assertBitEqual(normed, expected, "normed, " + label)
                }
            }
        }
    }

    /// Inputs the kernel does not take fall back to the two ops.
    func testUnsupportedInputsFallBack() {
        let x = MLXRandom.normal([2, 64]).asType(.float16)
        let wide = MLXArray.ones([64]).asType(.float32)
        let (sum, normed) = residualRMSNorm(x, x, weight: wide, eps: 1e-5)
        assertBitEqual(sum, x + x, "mixed dtype sum")
        assertBitEqual(normed, MLXFast.rmsNorm(x + x, weight: wide, eps: 1e-5), "mixed dtype norm")
        let row = MLXRandom.normal([1, 64]).asType(.float16)
        let w = MLXArray.ones([64]).asType(.float16)
        let (bsum, bnormed) = residualRMSNorm(x, row, weight: w, eps: 1e-5)
        assertBitEqual(bsum, x + row, "broadcast sum")
        assertBitEqual(bnormed, MLXFast.rmsNorm(x + row, weight: w, eps: 1e-5), "broadcast norm")
    }

    /// Rows under 8 elements and the CPU take the two ops (the kernel needs neither).
    func testNarrowRowsAndCPUFallBack() {
        let x = MLXRandom.normal([3, 4]).asType(.float16)
        let w = MLXArray.ones([4]).asType(.float16)
        let (sum, normed) = residualRMSNorm(x, x, weight: w, eps: 1e-5)
        assertBitEqual(sum, x + x, "narrow sum")
        assertBitEqual(normed, MLXFast.rmsNorm(x + x, weight: w, eps: 1e-5), "narrow norm")
        let empty = MLXArray.zeros([0, 64]).asType(.float16)
        let ew = MLXArray.ones([64]).asType(.float16)
        let (esum, enormed) = residualRMSNorm(empty, empty, weight: ew, eps: 1e-5)
        XCTAssertEqual(esum.shape, [0, 64])
        XCTAssertEqual(enormed.shape, [0, 64])
        Device.withDefaultDevice(.cpu) {
            let x = MLXRandom.normal([2, 64])
            let w = MLXArray.ones([64])
            let (sum, normed) = residualRMSNorm(x, x, weight: w, eps: 1e-5)
            assertBitEqual(sum, x + x, "cpu sum")
            assertBitEqual(normed, MLXFast.rmsNorm(x + x, weight: w, eps: 1e-5), "cpu norm")
        }
    }

    // MARK: - Qwen 3.5

    private func configuration(hiddenSize: Int) throws -> Qwen35TextConfiguration {
        let json = """
            {
                "model_type": "qwen3_5",
                "hidden_size": \(hiddenSize), "num_hidden_layers": 4, "intermediate_size": 64,
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                "linear_num_value_heads": 2, "linear_num_key_heads": 1,
                "linear_key_head_dim": 16, "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4, "vocab_size": 32,
                "full_attention_interval": 2, "rms_norm_eps": 1e-6,
                "num_experts": 0, "num_experts_per_tok": 0,
                "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16
            }
            """
        return try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(json.utf8))
    }

    /// A 5-token prefill, three compiled single-token decode steps, then a 3-token verify step.
    private func logits(_ model: Qwen35TextModel) throws -> [Float] {
        let cache = try model.newCache(parameters: nil)
        let steps: [[Int32]] = [[1, 2, 3, 4, 5], [6], [7], [8], [9, 10, 11]]
        var result: [Float] = []
        for tokens in steps {
            let output = model(MLXArray(tokens).reshaped(1, tokens.count), cache: cache)
            eval(output)
            result += output.asType(.float32).asArray(Float.self)
        }
        return result
    }

    private func assertFusedModelMatches(hiddenSize: Int) throws {
        let config = try configuration(hiddenSize: hiddenSize)
        let (stock, fused) = withRandomState(MLXRandom.RandomState(seed: 23)) {
            let stock = Qwen35TextModel(config)
            let fused = Qwen35TextModel(config)
            let half = stock.parameters().mapValues { $0.asType(.float16) }
            stock.update(parameters: half)
            fused.update(parameters: half)
            return (stock, fused)
        }
        var layers = 0
        for case let layer as ResidualRMSNormFusing in fused.modules() {
            layer.fusesResidualRMSNorm = true
            layers += 1
        }
        XCTAssertEqual(layers, 4)
        let expected = try logits(stock)
        XCTAssertGreaterThan(stock.model.compiledDecodeSegmentCount, 0)
        let actual = try logits(fused)
        XCTAssertGreaterThan(fused.model.compiledDecodeSegmentCount, 0)
        XCTAssertEqual(actual.count, expected.count)
        XCTAssertTrue(
            zip(actual, expected).allSatisfy { $0.bitPattern == $1.bitPattern },
            "hidden \(hiddenSize): fused logits differ")
    }

    /// The VLM decoder layer (the class a Ternary Bonsai 2 pack loads as): a GDN layer's eager
    /// prefill and its compiled single-token decode, fused against stock, bit for bit.
    func testQwen35VLMDecoderLayerFusedMatches() throws {
        let config = try JSONDecoder().decode(
            MLXVLM.Qwen35Configuration.TextConfiguration.self,
            from: Data(
                """
                {
                    "model_type": "qwen3_5",
                    "hidden_size": 5120, "num_hidden_layers": 4, "intermediate_size": 64,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
                    "linear_num_value_heads": 2, "linear_num_key_heads": 1,
                    "linear_key_head_dim": 16, "linear_value_head_dim": 16,
                    "linear_conv_kernel_dim": 4, "vocab_size": 32,
                    "full_attention_interval": 2, "rms_norm_eps": 1e-6,
                    "num_experts": 0, "num_experts_per_tok": 0,
                    "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16
                }
                """.utf8))
        let (stock, fused) = withRandomState(MLXRandom.RandomState(seed: 29)) {
            let stock = Qwen35Language.DecoderLayer(config, layerIdx: 0)
            let fused = Qwen35Language.DecoderLayer(config, layerIdx: 0)
            let half = stock.parameters().mapValues { $0.asType(.float16) }
            stock.update(parameters: half)
            fused.update(parameters: half)
            return (stock, fused)
        }
        XCTAssertTrue(stock.isLinear)
        // Compiled decode is for inference only (`supportsCompiledDecode`), as a loaded model is.
        stock.train(false)
        fused.train(false)
        fused.fusesResidualRMSNorm = true
        let prompt = (MLXRandom.normal([1, 5, 5120], key: MLXRandom.key(5)) * 4).asType(.float16)
        let step = (MLXRandom.normal([1, 1, 5120], key: MLXRandom.key(6)) * 4).asType(.float16)
        func run(_ layer: Qwen35Language.DecoderLayer) -> [MLXArray] {
            let cache = MambaCache()
            let a = layer(prompt, attentionMask: nil, ssmMask: nil, cache: cache, positionIds: nil)
            let b = layer(step, attentionMask: nil, ssmMask: nil, cache: cache, positionIds: nil)
            eval(a, b)
            return [a, b]
        }
        let expected = run(stock)
        XCTAssertTrue(stock.compiledGDNIsCompiled, "the decode step did not take the compiled trace")
        let actual = run(fused)
        XCTAssertTrue(fused.compiledGDNIsCompiled, "the decode step did not take the compiled trace")
        assertBitEqual(actual[0], expected[0], "VLM layer prefill")
        assertBitEqual(actual[1], expected[1], "VLM layer compiled decode")
    }

    func testQwen35FusedSingleRowWidthMatches() throws {
        try assertFusedModelMatches(hiddenSize: 32)
    }

    func testQwen35FusedLoopedWidthMatches() throws {
        try assertFusedModelMatches(hiddenSize: 5120)
    }
}
