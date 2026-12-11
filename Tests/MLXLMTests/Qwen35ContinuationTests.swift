// Copyright © 2026 Apple Inc.
//
// Equivalence tests for Qwen3.5 windowed prefill and warm (cached-prefix)
// continuation, on a tiny random-weight model so they run in CI without
// downloads. The invariant under test: however a prompt reaches the KV cache
// — one shot, windowed chunks, or split across a warm continuation — the
// next-token logits must match, because M-RoPE positions must be anchored at
// the cache offset (plus the carried rope delta), never restarted at zero.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import XCTest

final class Qwen35ContinuationTests: XCTestCase {

    // MARK: - Tiny model

    private func makeTinyModel() throws -> Qwen35 {
        try Self.makeTinyModel()
    }

    /// A tiny random-weight Qwen3.5-VL.
    static func makeTinyModel() throws -> Qwen35 {
        let config = try tinyConfiguration(moe: false)
        // Pin the initializer weights. Task-local rather than MLXRandom.seed:
        // parallel tests must not share (or perturb) the global random stream.
        return withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen35(config) }
    }

    /// The same model with sparse-MoE MLPs, as `qwen3_5_moe` and `qwen3_8_moe` load it.
    static func makeTinyMoEModel() throws -> Qwen35MoE {
        let config = try tinyConfiguration(moe: true)
        return withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen35MoE(config) }
    }

    /// - Parameter towerPack: a `numen_vision_tower` block's JSON, for the quantized-tower form.
    static func tinyConfiguration(moe: Bool, towerPack: String? = nil) throws
        -> Qwen35Configuration
    {
        let towerPackEntry = towerPack.map { "\"numen_vision_tower\": \($0)," } ?? ""
        let experts =
            moe
            ? """
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            """ : ""
        let json = """
            {
                "model_type": "qwen3_5_vl",
                \(towerPackEntry)
                "image_token_id": 500,
                "video_token_id": 501,
                "vision_start_token_id": 502,
                "vision_end_token_id": 503,
                "vocab_size": 512,
                "text_config": {
                    \(experts)
                    "model_type": "qwen3_5",
                    "hidden_size": 64,
                    "num_hidden_layers": 4,
                    "intermediate_size": 128,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 32,
                    "vocab_size": 512,
                    "full_attention_interval": 2,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4,
                    "max_position_embeddings": 4096,
                    "rope_parameters": {
                        "type": "default",
                        "mrope_section": [8, 4, 4],
                        "rope_theta": 100000.0,
                        "partial_rotary_factor": 1.0
                    }
                },
                "vision_config": {
                    "model_type": "qwen3_vl",
                    "depth": 2,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "out_hidden_size": 64,
                    "num_heads": 2,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "num_position_embeddings": 64
                }
            }
            """
        return try JSONDecoder().decode(
            Qwen35Configuration.self, from: Data(json.utf8))
    }

    /// The shared continuation equivalences, configured for Qwen3.5-VL's token ids.
    private let continuation = ContinuationAssertions(
        imageTokenId: 500, visionStartTokenId: 502)

    private func textTokens(_ count: Int, seed: Int32 = 0) -> MLXArray {
        continuation.textTokens(count, seed: seed)
    }
    private func lastLogits(_ result: PrepareResult) throws -> (MLXArray, LMOutput.State?) {
        try continuation.lastLogits(result)
    }
    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        continuation.maxAbsDiff(a, b)
    }

    // MARK: - Tests

    func testDeclaresDualDialectToolFormat() throws {
        let model = try makeTinyModel()
        XCTAssertEqual(model.toolCallFormat, .qwen35)
        XCTAssertEqual(model.reasoningConfig, QwenReasoningProtocol.qwen35)
    }

    /// A warm continuation (prefix already in the cache, remainder prefilled
    /// on top — the ChatSession cross-turn / tool-restart flow) must produce
    /// the same next-token logits as one cold prefill of the concatenation.
    /// The decode path (token-by-token with state threaded) is the
    /// offset-correct control that bounds the numerical noise floor.
    func testWarmTextContinuationMatchesFullPrefill() throws {
        try continuation.assertWarmTextContinuation(try makeTinyModel())
    }

    /// Public callers may supply a rank-1 text remainder. It must be normalized
    /// before warm routing rather than interpreted as a batch whose size is the
    /// sequence length.
    func testRank1WarmContinuationMatchesFullPrefill() throws {
        try withRandomState(MLXRandom.RandomState(seed: 41)) {
            let model = try makeTinyModel()
            let t1 = textTokens(40)
            let t2 = textTokens(8, seed: 3)

            let fullCache = try model.newCache(parameters: nil)
            let (fullLogits, _) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: concatenated([t1, t2], axis: 1))),
                    cache: fullCache, state: nil, prefill: .init()))

            let warmCache = try model.newCache(parameters: nil)
            let (_, state) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: t1)), cache: warmCache, state: nil,
                    prefill: .init()))
            let (warmLogits, _) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: t2[0])), cache: warmCache, state: state,
                    prefill: .init()))

            XCTAssertLessThanOrEqual(
                maxAbsDiff(warmLogits, fullLogits), MatmulPrecision.splitTolerance,
                "rank-1 warm continuation diverged from full prefill")
        }
    }

    /// A warm cache continued without its anchor must throw. The model cannot
    /// tell whether the cached prefix held images, so continuing would risk
    /// silently repositioning the remainder; a text-only prefix is refused too
    /// rather than guessed at. A cold cache needs no anchor and still works.
    func testWarmContinuationWithoutStateThrows() throws {
        try withRandomState(MLXRandom.RandomState(seed: 19)) {
            let model = try makeTinyModel()

            let cache = try model.newCache(parameters: nil)
            XCTAssertNoThrow(
                try model.prepare(
                    LMInput(text: .init(tokens: textTokens(40))), cache: cache, state: nil,
                    prefill: .init(stepSize: 8)),
                "a long cold prefill carries no anchor and must not throw")

            XCTAssertThrowsError(
                try model.prepare(
                    LMInput(text: .init(tokens: textTokens(6, seed: 2)[0])), cache: cache,
                    state: nil,
                    prefill: .init())
            ) { error in
                guard
                    case ContinuationStateError.missingState(_, let key)? =
                        error as? ContinuationStateError
                else {
                    return XCTFail("expected ContinuationStateError.missingState, got \(error)")
                }
                XCTAssertEqual(key, "qwen35.ropeDeltas")
                XCTAssertTrue(
                    (error as? ContinuationStateError)?.errorDescription?
                        .contains("loadPromptCacheSnapshot") == true,
                    "error should name the snapshot loader")
            }
        }
    }

    /// With an image in turn 1, the rope delta the image accumulated must be
    /// carried into turn 2's prefill (the ChatSession cross-turn state
    /// threading): two-turn with threaded state ≡ one-shot full prefill.
    func testWarmImageContinuationMatchesFullPrefill() throws {
        try continuation.assertWarmImageContinuation(try makeTinyModel())
    }

    func testImageStateSurvivesPromptCacheRoundTrip() throws {
        try withRandomState(MLXRandom.RandomState(seed: 17)) {
            let model = try makeTinyModel()

            let pixels = MLXRandom.normal([16, 3 * 2 * 16 * 16])
            let frame = THW(1, 4, 4)
            let image = LMInput.ProcessedImage(pixels: pixels, frames: [frame])
            let bothImages = LMInput.ProcessedImage(
                pixels: concatenated([pixels, pixels]), frames: [frame, frame])
            let visionStart = MLXArray([Int32(502)]).expandedDimensions(axis: 0)
            let imageRun = MLXArray([Int32](repeating: 500, count: 4)).expandedDimensions(axis: 0)
            let turn1 = textTokens(12)
            let turn2 = concatenated(
                [textTokens(4, seed: 2), visionStart, imageRun, textTokens(6, seed: 4)], axis: 1)
            let turn3 = textTokens(8, seed: 6)
            let turn4 = concatenated(
                [textTokens(3, seed: 8), visionStart, imageRun, textTokens(5, seed: 10)], axis: 1)
            let full = concatenated([turn1, turn2, turn3, turn4], axis: 1)

            let coldCache = try model.newCache(parameters: nil)
            let (coldLogits, _) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: full), image: bothImages), cache: coldCache,
                    state: nil, prefill: .init()))

            let warmCache = try model.newCache(parameters: nil)
            let (_, turn1State) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: turn1)), cache: warmCache, state: nil,
                    prefill: .init()))
            let (_, savedState) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: turn2), image: image), cache: warmCache,
                    state: turn1State, prefill: .init()))
            XCTAssertNotNil(savedState)

            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent(UUID().uuidString)
                .appendingPathExtension("safetensors")
            defer { try? FileManager.default.removeItem(at: url) }
            try savePromptCache(url: url, cache: warmCache, state: savedState)

            let snapshot = try loadPromptCacheSnapshot(url: url)
            let missingStateCache = try loadPromptCacheSnapshot(url: url).cache
            let (warmTextLogits, warmTextState) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: turn3)), cache: warmCache, state: savedState,
                    prefill: .init()))
            let (restoredTextLogits, restoredTextState) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: turn3)), cache: snapshot.cache,
                    state: snapshot.state, prefill: .init()))

            XCTAssertLessThanOrEqual(
                maxAbsDiff(restoredTextLogits, warmTextLogits), 1e-6,
                "disk-restored state diverged on the text continuation")

            // The negative control: restoring the KV arrays while dropping the state
            // is what this whole feature exists to prevent. It used to decode at the
            // wrong positions; it must now fail loudly instead.
            XCTAssertThrowsError(
                try model.prepare(
                    LMInput(text: .init(tokens: turn3)), cache: missingStateCache, state: nil,
                    prefill: .init())
            ) { error in
                guard
                    case ContinuationStateError.missingState(_, let key)? =
                        error as? ContinuationStateError
                else {
                    return XCTFail("expected ContinuationStateError.missingState, got \(error)")
                }
                XCTAssertEqual(key, "qwen35.ropeDeltas")
            }

            let (warmImageLogits, _) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: turn4), image: image), cache: warmCache,
                    state: warmTextState, prefill: .init()))
            let (restoredImageLogits, _) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: turn4), image: image), cache: snapshot.cache,
                    state: restoredTextState, prefill: .init()))

            XCTAssertLessThanOrEqual(
                maxAbsDiff(restoredImageLogits, warmImageLogits), 1e-6,
                "disk-restored state diverged when a later turn added another image")
            XCTAssertLessThanOrEqual(
                maxAbsDiff(restoredImageLogits, coldLogits), MatmulPrecision.splitTolerance,
                "restored two-image continuation diverged from full prefill")
        }
    }

    /// The full three-turn round trip: a warm continuation whose remainder
    /// itself contains a new image must compute that image's positions from
    /// the anchor AND hand back a resume state that positions the following
    /// turn correctly — turn 3 reads back the delta turn 2 produced.
    func testImageMidContinuationResumeState() throws {
        try continuation.assertImageMidContinuationResumeState(try makeTinyModel())
    }

    /// `backboneHidden` (Task 3 review finding) must be position-correct on a
    /// warm cache: repeated state-less calls into a cache that already holds
    /// a prefix must anchor M-RoPE at the cache offset, not restart at zero —
    /// the same invariant `prepare`'s warm continuation upholds via
    /// `prepareContinuation`. The NumenKit speculative seam
    /// (`SpeculativeLoop.swift`) calls `backboneHidden` repeatedly against
    /// one growing cache within a turn, exactly this pattern.
    func testBackboneHiddenWarmCacheMatchesFullPrefill() throws {
        MLXRandom.seed(17)
        let model = try makeTinyModel()
        let t1 = textTokens(40)
        let t2 = textTokens(8, seed: 3)
        let full = concatenated([t1, t2], axis: 1)

        // Reference: one cold prefill of the whole sequence.
        let cacheF = try model.newCache(parameters: nil)
        let (logitsF, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: full)), cache: cacheF, state: nil, windowSize: nil))

        // Control: decode path, token by token, state threaded. Correct by
        // construction; its divergence from F is the numerical noise floor.
        let cacheD = try model.newCache(parameters: nil)
        let (_, s0) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t1)), cache: cacheD, state: nil, windowSize: nil))
        var state = s0
        var logitsD = MLXArray(0)
        for j in 0 ..< t2.dim(1) {
            let out = model(
                LMInput.Text(tokens: t2[0..., j ..< (j + 1)]), cache: cacheD, state: state)
            state = out.state
            logitsD = out.logits[0..., -1, 0...]
        }
        let noiseFloor = maxAbsDiff(logitsD, logitsF)

        // `backboneHidden` against a warm cache — the seam's own call
        // pattern: no carried state, repeated calls into one growing cache.
        let cacheB = try model.newCache(parameters: nil)
        _ = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t1)), cache: cacheB, state: nil, windowSize: nil))
        let hidden = model.backboneHidden(t2, cache: cacheB)
        let logitsB = model.backboneLogits(fromHidden: hidden)[0..., -1, 0...]

        let drift = maxAbsDiff(logitsB, logitsF)
        XCTAssertLessThanOrEqual(
            drift, max(noiseFloor * 10, 1e-3),
            "backboneHidden on a warm cache diverged from full prefill (noise floor \(noiseFloor))"
        )
    }

    /// A cache advanced only through `backboneHidden` carries no state, so `prepare`
    /// refuses to continue it. `textOnlyContinuationState()` is the state `prepare` would
    /// have produced for that text-only prefix: continuing with it must match both the
    /// state-threaded continuation and a one-shot full prefill.
    func testTextOnlyContinuationStateResumesSeamAdvancedCache() throws {
        MLXRandom.seed(23)
        let model = try makeTinyModel()
        let t1 = textTokens(40)
        let t2 = textTokens(8, seed: 3)
        let full = concatenated([t1, t2], axis: 1)

        let cacheF = try model.newCache(parameters: nil)
        let (logitsF, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: full)), cache: cacheF, state: nil, prefill: .init()))

        // Control: `prepare`'s own state, threaded.
        let cacheP = try model.newCache(parameters: nil)
        let (_, prepared) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t1)), cache: cacheP, state: nil, prefill: .init()))
        let (logitsP, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t2)), cache: cacheP, state: prepared,
                prefill: .init()))

        // Seam-advanced cache: no state exists; the synthesized one must stand in for it.
        let cacheB = try model.newCache(parameters: nil)
        _ = model.backboneHidden(t1, cache: cacheB)
        XCTAssertThrowsError(
            try model.prepare(
                LMInput(text: .init(tokens: t2)), cache: cacheB, state: nil, prefill: .init()),
            "a seam-advanced warm cache still fails closed without state")
        let (logitsB, resumed) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t2)), cache: cacheB,
                state: model.textOnlyContinuationState(), prefill: .init()))

        XCTAssertLessThanOrEqual(
            maxAbsDiff(logitsB, logitsP), 1e-5,
            "synthesized text-only state must continue exactly like prepare's own state")
        XCTAssertLessThanOrEqual(
            maxAbsDiff(logitsB, logitsF), 1e-3,
            "seam-advanced cache + synthesized state diverged from full prefill")
        XCTAssertNotNil(resumed, "continuing with the synthesized state must yield a resume state")
        // The resume state must itself continue the cache (decode-loop contract).
        XCTAssertNoThrow(
            try model.prepare(
                LMInput(text: .init(tokens: textTokens(3, seed: 5))), cache: cacheB,
                state: resumed, prefill: .init()))
    }

    /// Review Focus 3: speculative verify reads every position, so `backboneHidden` must never
    /// take #614's `lastTokenOnly` trim. 130 tokens on a 4-bit projection is a length #614 trims.
    func testBackboneHiddenReturnsEveryPositionOfQuantizedProjectionPrompt() throws {
        try withRandomState(MLXRandom.RandomState(seed: 29)) {
            let model = try makeTinyModel()
            quantize(model: model, groupSize: 32, bits: 4)
            eval(model)
            let count = 130
            let tokens = textTokens(count)

            let hidden = model.backboneHidden(tokens, cache: try model.newCache(parameters: nil))
            XCTAssertEqual(
                hidden.dim(1), count,
                "the speculative seam must return every position, not #614's trimmed tail")

            // Row-aligned with the regular (untrimmed) forward.
            let expected = model(
                LMInput.Text(tokens: tokens), cache: try model.newCache(parameters: nil),
                state: nil
            ).logits
            let actual = model.backboneLogits(fromHidden: hidden)
            guard actual.shape == expected.shape else {
                return XCTFail("seam logits \(actual.shape) vs forward \(expected.shape)")
            }
            XCTAssertLessThanOrEqual(maxAbsDiff(actual, expected), 1e-5)
        }
    }

    /// Windowed (chunked) prefill must produce the same first-token logits as
    /// the single-shot forward — on plain text and on an image-bearing prompt
    /// whose image straddles a window boundary.
    func testWindowedPrefillMatchesSingleShot() throws {
        try continuation.assertWindowedTextPrefill(try makeTinyModel())
    }

    func testWindowedImagePrefillMatchesSingleShot() throws {
        try continuation.assertWindowedImagePrefill(try makeTinyModel())
    }

    /// With a capacity-limited cache, the attention mask must span the keys
    /// the cache still presents, not the absolute offset: eviction begins once
    /// the prompt exceeds `maxTokens`, and a warm multi-token continuation is
    /// the flow that then builds a mask. Asserted on the attention caches only
    /// — the linear-attention layers keep recurrent Mamba caches.
    func testWarmContinuationAfterCacheRotationMatchesDecode() throws {
        for (capacity, suffixLength) in [(16, 6), (16, 1), (16, 23), (1, 6)] {
            let model = try makeTinyModel()
            let parameters = GenerateParameters(
                kvCache: KVCacheConfiguration(
                    capacity: try .init(maxTokens: capacity, preservedPrefixTokens: 0)))
            let cache = try model.newCache(parameters: parameters)
            let (_, initialState) = try lastLogits(
                model.prepare(
                    LMInput(text: .init(tokens: textTokens(capacity))), cache: cache, state: nil,
                    prefill: .init(chunking: .unchunked)))
            var state = initialState
            let decoded = textTokens(5, seed: 3)
            for index in 0 ..< decoded.dim(1) {
                let output = model(
                    .init(tokens: decoded[0..., index ..< index + 1]), cache: cache, state: state)
                eval(output.logits)
                state = output.state
            }
            let rotating = cache.compactMap { $0 as? RotatingKVCache }
            XCTAssertFalse(rotating.isEmpty)
            XCTAssertTrue(rotating.allSatisfy { $0.offset == capacity + 5 })

            let referenceCache = cache.map { $0.copy() }
            let suffix = textTokens(suffixLength, seed: 9)
            var referenceState = state
            var expected = [MLXArray]()
            for index in 0 ..< suffix.dim(1) {
                let output = model(
                    .init(tokens: suffix[0..., index ..< index + 1]), cache: referenceCache,
                    state: referenceState)
                eval(output.logits)
                expected.append(output.logits)
                referenceState = output.state
            }

            let result = try model.prepare(
                LMInput(text: .init(tokens: suffix)), cache: cache, state: state,
                prefill: .init(chunking: .unchunked))
            guard case .logits(let output) = result else {
                return XCTFail("expected logits from warm continuation")
            }
            XCTAssertLessThanOrEqual(
                maxAbsDiff(output.logits, concatenated(expected, axis: 1)),
                MatmulPrecision.splitTolerance)
            XCTAssertTrue(rotating.allSatisfy { $0.offset == capacity + 5 + suffixLength })
        }
    }

    /// Windowed prefill past the cache capacity must agree with token-by-token
    /// decode: each chunk's mask is cut to the retained window, so queries see
    /// the same sliding context eviction gives the decode path.
    func testWindowedPrefillBeyondCacheCapacityMatchesDecode() throws {
        let model = try makeTinyModel()
        let parameters = GenerateParameters(
            kvCache: KVCacheConfiguration(
                capacity: try .init(maxTokens: 16, preservedPrefixTokens: 0)))
        let tokens = textTokens(40)
        let referenceCache = try model.newCache(parameters: parameters)
        let (_, initialState) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: tokens[0..., 0 ..< 1])), cache: referenceCache,
                state: nil, prefill: .init()))
        var state = initialState
        var expected = MLXArray(0)
        for index in 1 ..< tokens.dim(1) {
            let output = model(
                .init(tokens: tokens[0..., index ..< index + 1]), cache: referenceCache,
                state: state)
            expected = output.logits[0..., -1, 0...]
            eval(expected)
            state = output.state
        }

        let cache = try model.newCache(parameters: parameters)
        let (actual, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: tokens)), cache: cache, state: nil,
                prefill: .init(stepSize: 7)))
        XCTAssertLessThanOrEqual(maxAbsDiff(actual, expected), MatmulPrecision.splitTolerance)
        let rotating = cache.compactMap { $0 as? RotatingKVCache }
        XCTAssertFalse(rotating.isEmpty)
        XCTAssertTrue(rotating.allSatisfy { $0.offset == 40 })
        XCTAssertEqual(rotating.first?.state.first?.dim(2), 16)
    }
}
