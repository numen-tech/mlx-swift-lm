// Copyright © 2026 Apple Inc.
//
// A GDN layer's recorded speculative-verify step, compiled (numen-tech/gemma4-qat#2178 item 2a),
// must match the eager recorded step bit for bit at every admitted row count (2 to 8): the layer
// output, the new conv and recurrent states, and the state the rollback record rebuilds after
// every shorter prefix.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXVLM

final class CompiledVerifyStepTests: XCTestCase {

    private func bits(_ a: MLXArray) -> MLXArray {
        a.dtype == .float32 ? a.view(dtype: .uint32) : a.view(dtype: .uint16)
    }

    private func assertBitEqual(_ a: MLXArray?, _ b: MLXArray?, _ message: String) {
        guard let a, let b else { return XCTAssertTrue(a == nil && b == nil, message) }
        XCTAssertEqual(a.dtype, b.dtype, message)
        XCTAssertEqual(a.shape, b.shape, message)
        XCTAssertTrue(MLX.arrayEqual(bits(a), bits(b)).item(Bool.self), message)
    }

    private func configuration(hiddenSize: Int) throws -> Qwen35Configuration.TextConfiguration {
        try JSONDecoder().decode(
            Qwen35Configuration.TextConfiguration.self,
            from: Data(
                """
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
                """.utf8))
    }

    /// Prefill 5 rows, then a recorded `rows`-row verify, then commit `kept` of them.
    private func run(
        _ layer: Qwen35Language.DecoderLayer, rows: Int, kept: Int, hidden: Int
    ) -> (output: MLXArray, conv: MLXArray?, rec: MLXArray?, committed: Bool) {
        let cache = MambaCache()
        let prompt = (MLXRandom.normal([1, 5, hidden], key: MLXRandom.key(5)) * 4).asType(.float16)
        let verify = (MLXRandom.normal([1, rows, hidden], key: MLXRandom.key(6)) * 4)
            .asType(.float16)
        let p = layer.forward(
            prompt, attentionMask: nil, ssmMask: nil, cache: cache, positionIds: nil,
            checkpointAfter: nil, allowCompiledDecode: false, allowCompiledVerify: true)
        eval(p)
        cache.beginRollbackRecording()
        let out = layer.forward(
            verify, attentionMask: nil, ssmMask: nil, cache: cache, positionIds: nil,
            checkpointAfter: nil, allowCompiledDecode: false, allowCompiledVerify: true)
        eval(out)
        let committed = cache.commitRollback(keepingRows: kept)
        if let c = cache[0] { eval(c) }
        if let r = cache[1] { eval(r) }
        return (out, cache[0], cache[1], committed)
    }

    func testCompiledVerifyMatchesEagerRecordedStep() throws {
        for hidden in [32, 5120] {
            let config = try configuration(hiddenSize: hidden)
            let (stock, compiled) = withRandomState(MLXRandom.RandomState(seed: 31)) {
                let stock = Qwen35Language.DecoderLayer(config, layerIdx: 0)
                let compiled = Qwen35Language.DecoderLayer(config, layerIdx: 0)
                let half = stock.parameters().mapValues { $0.asType(.float16) }
                stock.update(parameters: half)
                compiled.update(parameters: half)
                return (stock, compiled)
            }
            XCTAssertTrue(stock.isLinear)
            stock.train(false)
            compiled.train(false)
            compiled.compilesVerifyStep = true
            for rows in 2 ... Qwen35Language.DecoderLayer.compiledVerifyMaxRows {
                for kept in 1 ... rows {
                    let label = "hidden \(hidden) rows \(rows) kept \(kept)"
                    let e = run(stock, rows: rows, kept: kept, hidden: hidden)
                    let c = run(compiled, rows: rows, kept: kept, hidden: hidden)
                    XCTAssertTrue(e.committed, "eager commit, " + label)
                    XCTAssertTrue(c.committed, "compiled commit, " + label)
                    assertBitEqual(c.output, e.output, "output, " + label)
                    assertBitEqual(c.conv, e.conv, "conv state, " + label)
                    assertBitEqual(c.rec, e.rec, "recurrent state, " + label)
                }
            }
            XCTAssertFalse(stock.compiledVerifyIsCompiled, "the stock layer compiled its verify")
            XCTAssertTrue(compiled.compiledVerifyIsCompiled, "the verify step did not compile")
        }
    }

    /// Without a recording the compiled route stays off (a plain multi-row step is a prefill).
    func testUnrecordedStepStaysEager() throws {
        let config = try configuration(hiddenSize: 32)
        let layer = Qwen35Language.DecoderLayer(config, layerIdx: 0)
        layer.train(false)
        layer.compilesVerifyStep = true
        let cache = MambaCache()
        let x = MLXRandom.normal([1, 5, 32]).asType(.float16)
        eval(
            layer.forward(
                x, attentionMask: nil, ssmMask: nil, cache: cache, positionIds: nil,
                checkpointAfter: nil, allowCompiledDecode: false, allowCompiledVerify: true))
        eval(
            layer.forward(
                x[0..., ..<3, 0...], attentionMask: nil, ssmMask: nil, cache: cache,
                positionIds: nil, checkpointAfter: nil, allowCompiledDecode: false,
                allowCompiledVerify: true))
        XCTAssertFalse(layer.compiledVerifyIsCompiled)
    }
}
