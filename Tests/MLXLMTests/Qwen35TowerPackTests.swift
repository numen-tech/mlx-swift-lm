// Copyright © 2026 Apple Inc.
//
// The quantized-tower pack form of a Qwen3.5 VLM (`numen_vision_tower`): the patch embed as a
// linear layer over the unfolded patch, the tower's float dtype read where a quantized weight
// cannot say it, the staged evaluation of the tower, and the config block's refusals. All on
// tiny random-weight models, so they run without a checkpoint.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXVLM

final class Qwen35TowerPackTests: XCTestCase {

    private static let packJSON = """
        {"bits": 8, "group_size": 32, "mode": "affine", "patch_embed": "linear",
         "patch_embed_input_order": "T,H,W,C"}
        """

    private func visionConfiguration(linear: Bool) throws -> Qwen3VLConfiguration.VisionConfiguration
    {
        try Qwen35ContinuationTests.tinyConfiguration(
            moe: false, towerPack: linear ? Self.packJSON : nil
        ).visionConfiguration
    }

    /// A Conv3d tower and the linear-patch-embed tower holding the same weights, the patch
    /// weight reshaped as the pack builder stores it.
    private func towerPair() throws -> (conv: Qwen3VLVision.VisionModel, linear: Qwen3VLVision.VisionModel)
    {
        let conv = try withRandomState(MLXRandom.RandomState(seed: 3)) {
            Qwen3VLVision.VisionModel(try visionConfiguration(linear: false))
        }
        let linear = Qwen3VLVision.VisionModel(try visionConfiguration(linear: true))
        var weights = Dictionary(uniqueKeysWithValues: conv.parameters().flattened())
        let patch = try XCTUnwrap(weights["patch_embed.proj.weight"])
        XCTAssertEqual(patch.ndim, 5)
        weights["patch_embed.proj.weight"] = patch.reshaped(patch.dim(0), -1)
        try linear.update(
            parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(conv, linear)
        return (conv, linear)
    }

    /// 16 patches of a 4 x 4 grid, one row a patch in the processor's (C, T, H, W) order.
    private func pixels(seed: UInt64 = 5) -> MLXArray {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.normal([16, 3 * 2 * 16 * 16])
        }
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    // MARK: - Config

    func testPackBlockSelectsTheLinearPatchEmbed() throws {
        let stock = try Qwen35ContinuationTests.tinyConfiguration(moe: false)
        XCTAssertNil(stock.visionTowerPack)
        XCTAssertFalse(stock.visionConfiguration.usesLinearPatchEmbed)

        let pack = try Qwen35ContinuationTests.tinyConfiguration(
            moe: false, towerPack: Self.packJSON)
        XCTAssertEqual(pack.visionTowerPack?.bits, 8)
        XCTAssertEqual(pack.visionTowerPack?.groupSize, 32)
        XCTAssertEqual(pack.visionTowerPack?.mode, "affine")
        XCTAssertTrue(pack.visionConfiguration.usesLinearPatchEmbed)

        let model = Qwen3VLVision.VisionModel(pack.visionConfiguration)
        let proj = try XCTUnwrap(model.patchEmbed.proj as? Linear)
        XCTAssertEqual(proj.weight.shape, [32, 2 * 16 * 16 * 3])
        XCTAssertTrue(
            Qwen3VLVision.VisionModel(stock.visionConfiguration).patchEmbed.proj is Conv3d)
    }

    /// A block this build cannot run fails the decode, one row a form.
    func testUnsupportedPackBlocksAreRefused() {
        let rows: [(name: String, json: String)] = [
            (
                "conv patch embed",
                """
                {"bits": 8, "group_size": 64, "mode": "affine", "patch_embed": "conv3d",
                 "patch_embed_input_order": "T,H,W,C"}
                """
            ),
            (
                "channel-first order",
                """
                {"bits": 8, "group_size": 64, "mode": "affine", "patch_embed": "linear",
                 "patch_embed_input_order": "C,T,H,W"}
                """
            ),
            ("missing order", #"{"bits": 8, "group_size": 64, "mode": "affine", "patch_embed": "linear"}"#),
            ("missing bits", #"{"patch_embed": "linear", "patch_embed_input_order": "T,H,W,C"}"#),
            (
                "zero bits",
                #"{"bits": 0, "group_size": 64, "mode": "affine", "patch_embed": "linear", "patch_embed_input_order": "T,H,W,C"}"#
            ),
            (
                "negative group size",
                #"{"bits": 8, "group_size": -1, "mode": "affine", "patch_embed": "linear", "patch_embed_input_order": "T,H,W,C"}"#
            ),
            (
                "unknown mode",
                #"{"bits": 8, "group_size": 64, "mode": "unknown", "patch_embed": "linear", "patch_embed_input_order": "T,H,W,C"}"#
            ),
            ("not an object", "true"),
        ]
        for row in rows {
            XCTAssertThrowsError(
                try Qwen35ContinuationTests.tinyConfiguration(moe: false, towerPack: row.json),
                row.name)
        }
    }

    // MARK: - Tower

    /// The linear patch embed is the Conv3d's arithmetic: same weights, same features.
    func testLinearPatchEmbedMatchesConv3d() throws {
        let (conv, linear) = try towerPair()
        let input = pixels()
        let grid = [THW(1, 4, 4)]
        let (expected, _) = conv(input, gridTHW: grid)
        let (actual, _) = linear(input, gridTHW: grid)
        XCTAssertEqual(actual.shape, expected.shape)
        XCTAssertLessThanOrEqual(maxAbsDiff(actual, expected), 1e-4)
        XCTAssertEqual(linear.pixelDType, conv.pixelDType)
    }

    /// With every tower linear quantized (patch embed included) the pixel dtype is still the
    /// tower's float dtype, and the features stay close to the float tower's.
    func testQuantizedTowerKeepsItsFloatPixelDType() throws {
        let (conv, linear) = try towerPair()
        quantize(model: linear, groupSize: 32, bits: 8, filter: { _, module in module is Linear })
        eval(linear)
        XCTAssertTrue(linear.patchEmbed.proj is QuantizedLinear)
        XCTAssertNil(linear.patchEmbed.floatDType)
        XCTAssertEqual(linear.pixelDType, .float32)
        XCTAssertEqual(linear.pixelDType, conv.pixelDType)

        let input = pixels()
        let grid = [THW(1, 4, 4)]
        let (expected, _) = conv(input, gridTHW: grid)
        let (actual, _) = linear(input, gridTHW: grid)
        let scale = abs(expected).max().item(Float.self)
        XCTAssertLessThanOrEqual(maxAbsDiff(actual, expected), 0.05 * max(scale, 1))
    }

    /// The staged evaluation changes when the tower is evaluated, never what it computes.
    func testStagedEvaluationIsBitIdentical() throws {
        let (_, linear) = try towerPair()
        quantize(model: linear, groupSize: 32, bits: 8, filter: { _, module in module is Linear })
        let input = pixels()
        let grid = [THW(1, 4, 4)]
        let (lazy, _) = linear(input, gridTHW: grid)
        for every in [1, 2, 3] {
            let (staged, _) = linear(input, gridTHW: grid, evalEveryBlocks: every)
            XCTAssertEqual(staged.dtype, lazy.dtype, "every \(every) blocks")
            XCTAssertTrue(arrayEqual(staged, lazy).item(Bool.self), "every \(every) blocks")
        }
    }

    /// `sanitize` keeps a linear patch weight as stored and still transposes a channel-first
    /// Conv3d weight.
    func testSanitizeKeepsALinearPatchWeight() throws {
        let config = try visionConfiguration(linear: true)
        let rows: [(name: String, shape: [Int], expected: [Int])] = [
            ("float linear", [32, 1536], [32, 1536]),
            ("packed linear", [32, 384], [32, 384]),
            ("channel-last conv", [32, 2, 16, 16, 3], [32, 2, 16, 16, 3]),
            ("channel-first conv", [32, 3, 2, 16, 16], [32, 2, 16, 16, 3]),
        ]
        for row in rows {
            let sanitized = Qwen3VLVision.VisionModel.sanitize(
                weights: ["vision_tower.patch_embed.proj.weight": MLXArray.zeros(row.shape)],
                config: config)
            XCTAssertEqual(
                sanitized["vision_tower.patch_embed.proj.weight"]?.shape, row.expected, row.name)
        }
    }

    // MARK: - Model

    /// A pack-form model runs an image turn, and the staged tower gives the logits of the lazy one.
    func testPackFormModelRunsAnImageTurn() throws {
        let config = try Qwen35ContinuationTests.tinyConfiguration(
            moe: false, towerPack: Self.packJSON)
        let model = withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen35(config) }
        quantize(
            model: model, groupSize: 32, bits: 8,
            filter: { path, module in path.hasPrefix("vision_tower.") && module is Linear })
        eval(model)

        let tokens = MLXArray([Int32(7), 9, 502] + [Int32](repeating: 500, count: 4) + [503, 11])
            .expandedDimensions(axis: 0)
        let image = LMInput.ProcessedImage(pixels: pixels(), frames: [THW(1, 4, 4)])
        func logits(every: Int) throws -> MLXArray {
            model.visionEvalEveryBlocks = every
            let cache = try model.newCache(parameters: nil)
            let result = try model.prepare(
                LMInput(text: .init(tokens: tokens), image: image), cache: cache, state: nil,
                prefill: .init())
            guard case .logits(let output) = result else {
                XCTFail("expected logits")
                return MLXArray(0)
            }
            eval(output.logits)
            return output.logits
        }
        let lazy = try logits(every: 0)
        XCTAssertTrue(all(isFinite(lazy)).item(Bool.self))
        XCTAssertTrue(arrayEqual(try logits(every: 1), lazy).item(Bool.self))
    }
}
