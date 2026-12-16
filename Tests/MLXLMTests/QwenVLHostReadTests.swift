// A Qwen VL forward pass branches only on host data.
//
// A host read of a value the GPU computed commits a command buffer and waits for it. When the
// system refuses that buffer (iOS revokes GPU submission once the app is in the background), a
// caller's scoped MLX error handler returns and the read hands back an unwritten buffer; the
// range, index or count built from it then traps. That killed an image prefill on an iPhone SE
// (2nd generation): the vision tower read its frame boundaries back from the device once a
// block, and a refused read left `queries[0..., 0..., start ..< end, 0...]` with bounds that did
// not fit 32 bits.
//
// A refusal cannot be produced on a Mac, so these tests pin what makes one harmless: the pass
// reads nothing back from the device (counted in kernel dispatches, command-buffer commits and
// host waits, `GPUCounters`), and what it now computes on the host equals what it read from the
// device before.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

@testable import MLXVLM

final class QwenVLHostReadTests: XCTestCase {

    private let imageTokenId = 500
    private let videoTokenId = 501
    private let visionStartTokenId = 502
    private let visionEndTokenId = 503
    private let mergeSize = 2

    // MARK: - GPU work counted

    /// What `body` asks of the GPU. `dispatches` are kernel launches and `commits` command
    /// buffers: code that only builds a graph and reads host data has none of either, and a host
    /// read of a device-computed value has both. `waits` are the times the host blocks on the
    /// GPU, one for each `eval` or read with work in flight (MLX skips a wait whose work has
    /// already finished, so a count can only come out lower than the evaluations made; MLX also
    /// commits when a command buffer fills up, so commits bound evaluations from above only).
    private func gpuWork(_ body: () throws -> Void) rethrows -> GPUCounters.Snapshot {
        Stream.gpu.synchronize()
        let before = GPUCounters.snapshot()
        try body()
        return GPUCounters.snapshot() - before
    }

    private func hostWaits(_ body: () throws -> Void) rethrows -> UInt64 {
        try gpuWork(body).waits
    }

    private func assertNoGPUWork(
        _ work: GPUCounters.Snapshot, _ message: String, file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(work.dispatches, 0, "kernel dispatches: \(message)", file: file, line: line)
        XCTAssertEqual(work.commits, 0, "commits: \(message)", file: file, line: line)
        XCTAssertEqual(work.waits, 0, "host waits: \(message)", file: file, line: line)
    }

    /// The lazy tower builds its whole graph without waiting on the GPU: no block reads its
    /// frame boundaries back from the device (it was one wait a block).
    func testLazyTowerBuildsWithoutAHostWait() throws {
        let config = try Qwen35ContinuationTests.tinyConfiguration(moe: false).visionConfiguration
        let tower = withRandomState(MLXRandom.RandomState(seed: 3)) {
            Qwen3VLVision.VisionModel(config)
        }
        eval(tower)
        let pixels = withRandomState(MLXRandom.RandomState(seed: 5)) {
            MLXRandom.normal([32, 3 * 2 * 16 * 16])
        }
        eval(pixels)
        var output: MLXArray?
        let built = gpuWork {
            output = tower(pixels, gridTHW: [THW(1, 4, 4), THW(1, 4, 4)]).0
        }
        assertNoGPUWork(built, "building the tower's graph")
        eval(try XCTUnwrap(output))
    }

    /// The staged tower waits once a stage (the embeddings, then each block) and never between
    /// stages. Before the frame boundaries were host data it waited once more a block, for the
    /// read-back, and that read is where a refused buffer became a trap.
    func testStagedTowerWaitsOnceAStage() throws {
        let config = try Qwen35ContinuationTests.tinyConfiguration(moe: false).visionConfiguration
        let tower = withRandomState(MLXRandom.RandomState(seed: 3)) {
            Qwen3VLVision.VisionModel(config)
        }
        eval(tower)
        let pixels = withRandomState(MLXRandom.RandomState(seed: 5)) {
            MLXRandom.normal([16, 3 * 2 * 16 * 16])
        }
        eval(pixels)
        let grid = [THW(1, 4, 4)]
        var lazyOutput: MLXArray?
        let lazy = try gpuWork {
            lazyOutput = tower(pixels, gridTHW: grid).0
            eval(try XCTUnwrap(lazyOutput))
        }
        var stagedOutput: MLXArray?
        let staged = try gpuWork {
            stagedOutput = tower(pixels, gridTHW: grid, evalEveryBlocks: 1).0
            eval(try XCTUnwrap(stagedOutput))  // the merger, which follows the last stage
        }
        let stages = UInt64(1 + tower.blocks.count)
        XCTAssertGreaterThanOrEqual(staged.commits, stages, "the tower is evaluated a stage at a time")
        XCTAssertLessThanOrEqual(staged.waits, stages + 1, "one wait a stage, and one for the merger")
        XCTAssertEqual(
            staged.dispatches, lazy.dispatches,
            "the staged tower launches the lazy tower's kernels and none for a read-back")
    }

    /// The image-to-token merge and the M-RoPE positions of an image prompt are built without a
    /// wait on the GPU: the visual token positions, the image counts and the position maxima all
    /// come from the token ids on the host.
    func testRopeIndexAndVisualPositionsNeedNoHostWait() {
        let ids = prompt(frames: [THW(1, 4, 6), THW(1, 2, 4)], leading: 3, between: 2, trailing: 4)
        let tokens = MLXArray(ids.map(Int32.init)).expandedDimensions(axis: 0)
        eval(tokens)
        var positions: MLXArray?
        var visual: [Int] = []
        let built = gpuWork {
            visual = QwenVL.hostPositions(of: [imageTokenId, videoTokenId], in: tokens)
            positions =
                Qwen3VLLanguage.getRopeIndex(
                    inputIds: tokens, imageGridTHW: [THW(1, 4, 6), THW(1, 2, 4)],
                    videoGridTHW: nil, spatialMergeSize: mergeSize, imageTokenId: imageTokenId,
                    videoTokenId: videoTokenId, visionStartTokenId: visionStartTokenId
                ).0
        }
        assertNoGPUWork(built, "the visual token positions and M-RoPE positions of an image prompt")
        XCTAssertEqual(visual, ids.indices.filter { ids[$0] == imageTokenId })
        XCTAssertEqual(positions?.shape, [3, 1, ids.count])
    }

    /// A whole image turn of a tiny model with the processor's input (token ids and its all-ones
    /// mask, neither evaluated beforehand), over the two prefill paths. With the lazy tower and a
    /// prompt inside the prefill window, `prepare` only builds a graph: no GPU work at all (it
    /// was eight waits: one a block for the frame boundaries, six for the visual token
    /// positions, the mask's lengths and the M-RoPE counts and maxima). With the staged tower
    /// and a windowed prefill it waits for the tower's stages and once for the windows' cache.
    func testImageTurnWaitsOnlyForItsEvaluations() throws {
        let config = try Qwen35ContinuationTests.tinyConfiguration(moe: false)
        let model = withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen35(config) }
        eval(model)
        let ids = [7, 9, visionStartTokenId] + [Int](repeating: imageTokenId, count: 4)
            + [visionEndTokenId, 11, 12, 13]
        let pixels = withRandomState(MLXRandom.RandomState(seed: 5)) {
            MLXRandom.normal([16, 3 * 2 * 16 * 16])
        }
        eval(pixels)
        func prepared(stagedTower: Bool, window: Int) throws -> (GPUCounters.Snapshot, MLXArray) {
            model.visionEvalEveryBlocks = stagedTower ? 1 : 0
            let cache = try model.newCache(parameters: nil)
            // As `Qwen3VLProcessor` builds them.
            let text = LMInput.Text(
                tokens: MLXArray(ids, [1, ids.count]),
                mask: MLXArray.hostOnesMask(count: ids.count))
            var logits: MLXArray?
            let work = try gpuWork {
                let result = try model.prepare(
                    LMInput(text: text, image: .init(pixels: pixels, frames: [THW(1, 4, 4)])),
                    cache: cache, state: nil, prefill: .init(stepSize: window))
                guard case .logits(let output) = result else { return XCTFail("expected logits") }
                logits = output.logits
            }
            return (work, try XCTUnwrap(logits))
        }

        let (singleShot, singleShotLogits) = try prepared(stagedTower: false, window: 512)
        assertNoGPUWork(singleShot, "a lazy-tower image turn inside the prefill window")
        eval(singleShotLogits)
        XCTAssertTrue(all(isFinite(singleShotLogits)).item(Bool.self))

        let towerStages = UInt64(1 + config.visionConfiguration.depth)
        let (shortStaged, shortStagedLogits) = try prepared(stagedTower: true, window: 512)
        XCTAssertLessThanOrEqual(shortStaged.waits, towerStages, "staged tower, single-shot prefill")
        eval(shortStagedLogits)
        XCTAssertTrue(
            arrayEqual(shortStagedLogits, singleShotLogits).item(Bool.self),
            "staging changes when the tower is evaluated, not what the turn computes")

        let (windowed, windowedLogits) = try prepared(stagedTower: true, window: 4)
        XCTAssertLessThanOrEqual(
            windowed.waits, towerStages + 1,
            "an image turn waits for its tower stages and its prefill, not for host reads")
        eval(windowedLogits)
        XCTAssertTrue(all(isFinite(windowedLogits)).item(Bool.self))
    }

    // MARK: - Host values equal the device's

    private struct Layout {
        let name: String
        let ids: [Int]
        let images: [THW]?
        let videos: [THW]?
        var mask: [Int32]? = nil
        var offset = 0
    }

    private func vision(_ frame: THW, token: Int) -> [Int] {
        [visionStartTokenId]
            + [Int](repeating: token, count: frame.product / (mergeSize * mergeSize))
            + [visionEndTokenId]
    }

    private func prompt(frames: [THW], leading: Int, between: Int, trailing: Int) -> [Int] {
        var ids = [Int](repeating: 1, count: leading)
        for (index, frame) in frames.enumerated() {
            if index > 0 { ids += [Int](repeating: 3, count: between) }
            ids += vision(frame, token: imageTokenId)
        }
        return ids + [Int](repeating: 2, count: trailing)
    }

    /// `getRopeIndex` gives the positions and deltas of the implementation that read its counts
    /// and maxima back from the device (`deviceReadRopeIndex`, kept below as the reference).
    func testRopeIndexMatchesTheDeviceReadReference() {
        let one = THW(1, 4, 6)
        let two = THW(1, 2, 4)
        let tall = THW(1, 8, 2)
        let clip = THW(2, 4, 4)
        let padded = prompt(frames: [one], leading: 2, between: 0, trailing: 3)
        let layouts: [Layout] = [
            Layout(
                name: "one image",
                ids: prompt(frames: [one], leading: 3, between: 0, trailing: 4), images: [one],
                videos: nil),
            Layout(
                name: "image first",
                ids: prompt(frames: [one], leading: 0, between: 0, trailing: 5), images: [one],
                videos: nil),
            Layout(
                name: "image last",
                ids: prompt(frames: [two], leading: 4, between: 0, trailing: 0), images: [two],
                videos: nil),
            Layout(
                name: "two images",
                ids: prompt(frames: [one, two], leading: 3, between: 2, trailing: 4),
                images: [one, two], videos: nil),
            Layout(
                name: "adjacent images, a tall grid",
                ids: prompt(frames: [tall, two, one], leading: 1, between: 0, trailing: 1),
                images: [tall, two, one], videos: nil),
            Layout(
                name: "warm continuation",
                ids: prompt(frames: [two], leading: 2, between: 0, trailing: 3), images: [two],
                videos: nil, offset: 137),
            Layout(
                name: "video",
                ids: [1, 1] + vision(clip, token: videoTokenId) + [2, 2, 2], images: nil,
                videos: [clip]),
            Layout(
                name: "image then video",
                ids: [1] + vision(two, token: imageTokenId) + [3]
                    + vision(clip, token: videoTokenId) + [2],
                images: [two], videos: [clip]),
            Layout(name: "no vision tokens, a grid given", ids: [1, 2, 3, 4, 5], images: [two], videos: nil),
            Layout(
                name: "vision start as the last token", ids: [1, 2, 3, visionStartTokenId],
                images: [two], videos: nil),
            Layout(
                name: "padding masked out",
                ids: padded + [imageTokenId, imageTokenId, 9], images: [one], videos: nil,
                mask: [Int32](repeating: 1, count: padded.count) + [0, 0, 0]),
            Layout(name: "text only", ids: [1, 2, 3, 4], images: nil, videos: nil, offset: 12),
        ]
        // A mask of one column covers every position, as it broadcast on the device.
        let columnMasked = prompt(frames: [two], leading: 2, between: 0, trailing: 3)
        let columnTokens = MLXArray(columnMasked.map(Int32.init)).expandedDimensions(axis: 0)
        let column = MLXArray([Int32(1)], [1, 1])
        func index(_ mask: MLXArray?, reference: Bool) -> (MLXArray, MLXArray) {
            let function = reference ? Self.deviceReadRopeIndex : Qwen3VLLanguage.getRopeIndex
            return function(
                columnTokens, [two], nil, mergeSize, imageTokenId, videoTokenId,
                visionStartTokenId, mask, 0)
        }
        XCTAssertEqual(
            index(column, reference: false).0.asArray(Int32.self),
            index(column, reference: true).0.asArray(Int32.self), "a [1, 1] mask")
        for layout in layouts {
            let tokens = MLXArray(layout.ids.map(Int32.init)).expandedDimensions(axis: 0)
            let mask = layout.mask.map { MLXArray($0).expandedDimensions(axis: 0) }
            let (positions, deltas) = Qwen3VLLanguage.getRopeIndex(
                inputIds: tokens, imageGridTHW: layout.images, videoGridTHW: layout.videos,
                spatialMergeSize: mergeSize, imageTokenId: imageTokenId,
                videoTokenId: videoTokenId, visionStartTokenId: visionStartTokenId,
                attentionMask: mask, positionOffset: layout.offset)
            let (expectedPositions, expectedDeltas) = Self.deviceReadRopeIndex(
                inputIds: tokens, imageGridTHW: layout.images, videoGridTHW: layout.videos,
                spatialMergeSize: mergeSize, imageTokenId: imageTokenId,
                videoTokenId: videoTokenId, visionStartTokenId: visionStartTokenId,
                attentionMask: mask, positionOffset: layout.offset)
            XCTAssertEqual(positions.shape, expectedPositions.shape, layout.name)
            XCTAssertEqual(
                positions.asType(.int32).asArray(Int32.self),
                expectedPositions.asType(.int32).asArray(Int32.self), layout.name)
            XCTAssertEqual(deltas.dtype, expectedDeltas.dtype, layout.name)
            XCTAssertEqual(
                deltas.asArray(Int32.self), expectedDeltas.asArray(Int32.self), layout.name)
        }
    }

    /// The frame boundaries of the tower's block-diagonal attention: one boundary a frame, a
    /// video's frames each `h * w` rows.
    func testCumulativeSequenceLengths() {
        let rows: [(name: String, grids: [THW], expected: [Int])] = [
            ("no grid", [], [0]),
            ("one image", [THW(1, 4, 6)], [0, 24]),
            ("two images", [THW(1, 4, 6), THW(1, 2, 4)], [0, 24, 32]),
            ("a clip then an image", [THW(3, 2, 2), THW(1, 4, 4)], [0, 4, 8, 12, 28]),
        ]
        for row in rows {
            XCTAssertEqual(
                Qwen3VLVision.VisionModel.cumulativeSequenceLengths(row.grids), row.expected,
                row.name)
        }
    }

    /// Token ids are read from their own storage whatever integer dtype they hold, and the
    /// positions of the visual tokens are flat, as the merge scatters by them.
    func testHostIntegersAndPositions() {
        let values = [7, 500, 500, 9, 501, 3]
        let rows: [(name: String, array: MLXArray)] = [
            ("int32", MLXArray(values.map(Int32.init))),
            ("int64", MLXArray(values.map(Int64.init))),
            ("uint32", MLXArray(values.map(UInt32.init))),
            ("int32 [2, 3]", MLXArray(values.map(Int32.init), [2, 3])),
            ("float32", MLXArray(values.map(Float.init))),
        ]
        for row in rows {
            XCTAssertEqual(row.array.hostIntegers, values, row.name)
            XCTAssertEqual(
                QwenVL.hostPositions(of: [500, 501], in: row.array), [1, 2, 4], row.name)
        }
    }

    /// The padding mask's lengths and its "hides something" verdict equal the device-side
    /// reductions they replaced, and reading them from a host mask does not wait on the GPU.
    func testMaskLengthsAndPaddingVerdictAreHostArithmetic() {
        let rows: [(name: String, mask: MLXArray, lengths: [Int], padded: Bool)] = [
            ("the processor's all-ones int8 row", MLXArray([Int8](repeating: 1, count: 6), [1, 6]), [6], false),
            ("two rows, one padded", MLXArray([Int32(1), 1, 1, 1, 0, 0], [2, 3]), [3, 1], true),
            ("rank one", MLXArray([Int32(1), 1, 0, 1]), [3], true),
            ("bool", MLXArray([true, true, false, true], [1, 4]), [3], true),
        ]
        for row in rows {
            eval(row.mask)
            let text = LMInput.Text(tokens: MLXArray.zeros(row.mask.shape, dtype: .int32), mask: row.mask)
            var lengths: [Int]?
            var padded: Bool?
            let work = gpuWork {
                lengths = text.sequenceLengths
                padded = text.carriesPaddingMask
            }
            assertNoGPUWork(work, row.name)
            XCTAssertEqual(lengths, row.lengths, row.name)
            XCTAssertEqual(padded, row.padded, row.name)
            XCTAssertEqual(
                lengths, row.mask.asType(.int32).sum(axis: -1).asArray(Int.self),
                "the device-side reduction, \(row.name)")
        }
        // A floating-point mask may be additive: it always counts as padding, and its lengths
        // truncate toward zero as the integer cast did.
        let float = LMInput.Text(
            tokens: MLXArray.zeros([1, 3], dtype: .int32), mask: MLXArray([Float(1), 0.9, 1], [1, 3]))
        XCTAssertTrue(float.carriesPaddingMask)
        XCTAssertEqual(float.sequenceLengths, [2])
        // "Equals one" is exact on a floating-point mask, where the lengths truncate.
        XCTAssertEqual(MLXArray([Float(1), 1.5, 0, 1]).hostIsOne, [true, false, false, true])
        // The processor's mask is host data: reading a fresh one needs no GPU work.
        var ones: [Bool] = []
        let work = gpuWork { ones = MLXArray.hostOnesMask(count: 5).hostIsOne }
        assertNoGPUWork(work, "a fresh processor mask")
        XCTAssertEqual(ones, [Bool](repeating: true, count: 5))
        XCTAssertEqual(MLXArray.hostOnesMask(count: 5).dtype, .int8)
        XCTAssertEqual(MLXArray.hostOnesMask(count: 5).shape, [1, 5])
    }

    /// The state a continuation hands back holds `ropeDeltas - cacheOffset` in the deltas' own
    /// shape and dtype as host data, so storing it and reading the next turn's anchor back
    /// (`cacheOffset + delta`) is no GPU work. Covered from `getRopeIndex`'s own deltas, the
    /// skipped row's zero included (a prompt whose last token opens a vision block).
    func testResumeStateRoundTripsTheAnchorOnTheHost() throws {
        let key = LMOutput.Key<MLXArray>("test.ropeDeltas")
        let rows: [(name: String, ids: [Int], frames: [THW], delta: Int)] = [
            ("one image", prompt(frames: [THW(1, 4, 6)], leading: 3, between: 0, trailing: 4), [THW(1, 4, 6)], -3),
            ("a skipped row", [1, 2, 3, visionStartTokenId], [THW(1, 2, 4)], 0),
        ]
        for row in rows {
            let tokens = MLXArray(row.ids.map(Int32.init)).expandedDimensions(axis: 0)
            eval(tokens)
            var anchor: Int?
            var stored: MLXArray?
            let work = try gpuWork {
                let deltas = Qwen3VLLanguage.getRopeIndex(
                    inputIds: tokens, imageGridTHW: row.frames, videoGridTHW: nil,
                    spatialMergeSize: mergeSize, imageTokenId: imageTokenId,
                    videoTokenId: videoTokenId, visionStartTokenId: visionStartTokenId
                ).1
                let state = QwenVL.continuationResumeState(ropeDeltas: deltas, cacheOffset: 40, key: key)
                stored = state[key]
                anchor = try QwenVL.continuationAnchor(
                    model: "test", key: key, cacheOffset: 64, batchSize: 1, state: state)
            }
            assertNoGPUWork(work, row.name)
            XCTAssertEqual(anchor, 64 + row.delta - 40, row.name)
            XCTAssertEqual(stored?.dtype, .int32, row.name)
            XCTAssertEqual(stored?.shape, [1], row.name)
        }
        // Deltas of another dtype keep the device-side subtraction.
        let wide = QwenVL.offsetRelative(ropeDeltas: MLXArray([Int64(-19)]), cacheOffset: 40)
        XCTAssertEqual(wide.asType(.int32).asArray(Int32.self), [-59])
    }

    // MARK: - Reference

    /// `Qwen3VLLanguage.getRopeIndex` as it was while it read the vision-start index, the image
    /// and video counts and each block's largest position back from the device. Kept verbatim as
    /// the oracle for `testRopeIndexMatchesTheDeviceReadReference`.
    private static func deviceReadRopeIndex(
        inputIds: MLXArray, imageGridTHW: [THW]?, videoGridTHW: [THW]?, spatialMergeSize: Int,
        imageTokenId: Int, videoTokenId: Int, visionStartTokenId: Int,
        attentionMask: MLXArray? = nil, positionOffset: Int = 0
    ) -> (MLXArray, MLXArray) {
        let (batchSize, seqLength) = (inputIds.dim(0), inputIds.dim(1))

        var positionIds = MLXArray(0 ..< seqLength).asType(.int32)
        positionIds = broadcast(positionIds[.newAxis, 0...], to: [batchSize, seqLength])

        guard inputIds.ndim > 0, imageGridTHW != nil || videoGridTHW != nil else {
            var positionIds3D = broadcast(
                positionIds[.newAxis, 0..., 0...], to: [3, batchSize, seqLength])
            if positionOffset != 0 {
                positionIds3D = positionIds3D + MLXArray(Int32(positionOffset))
            }
            let deltas = MLXArray(Array(repeating: Int32(positionOffset), count: batchSize))
            return (positionIds3D, deltas)
        }

        positionIds = ones(like: inputIds).asType(.int32)
        positionIds = broadcast(positionIds[.newAxis, 0..., 0...], to: [3, batchSize, seqLength])

        var mropePositionDeltas: [Int] = []
        let mask = attentionMask ?? ones(like: inputIds)

        for batchIdx in 0 ..< batchSize {
            var batchInputIds = inputIds[batchIdx, 0...]
            batchInputIds = `where`(
                mask[batchIdx, 0...] .== 1, batchInputIds, zeros(like: batchInputIds))

            let visionStartMask = (batchInputIds .== MLXArray(visionStartTokenId))
            let visionStartWeighted = `where`(
                visionStartMask, MLXArray(0 ..< seqLength), zeros(like: batchInputIds))
            let visionStartIdx = argMax(visionStartWeighted).item(Int.self)

            guard visionStartIdx < seqLength - 1 else { continue }

            let imageNums = ((batchInputIds .== MLXArray(imageTokenId)).asType(.int32).sum()).item(
                Int.self)
            let videoNums = ((batchInputIds .== MLXArray(videoTokenId)).asType(.int32).sum()).item(
                Int.self)

            let inputTokens = batchInputIds.asArray(Int32.self).map { Int($0) }
            var llmPosIdsList: [MLXArray] = []

            var st = 0
            var remainImages = imageNums
            var remainVideos = videoNums
            var imageIndex = 0
            var videoIndex = 0

            for _ in 0 ..< (imageNums + videoNums) {
                let edImage: Int
                if remainImages > 0, let idx = inputTokens[st...].firstIndex(of: imageTokenId) {
                    edImage = idx
                } else {
                    edImage = inputTokens.count + 1
                }

                let edVideo: Int
                if remainVideos > 0, let idx = inputTokens[st...].firstIndex(of: videoTokenId) {
                    edVideo = idx
                } else {
                    edVideo = inputTokens.count + 1
                }

                let (t, h, w, ed): (Int, Int, Int, Int)
                if edImage < edVideo {
                    guard let grid = imageGridTHW, imageIndex < grid.count else { break }
                    (t, h, w) = grid[imageIndex].values
                    imageIndex += 1
                    remainImages -= 1
                    ed = edImage
                } else {
                    guard let grid = videoGridTHW, videoIndex < grid.count else { break }
                    (t, h, w) = grid[videoIndex].values
                    videoIndex += 1
                    remainVideos -= 1
                    ed = edVideo
                }

                let llmGridT = t
                let llmGridH = h / spatialMergeSize
                let llmGridW = w / spatialMergeSize

                let stIdx: Int
                if let lastArray = llmPosIdsList.last {
                    stIdx = lastArray.max().item(Int.self) + 1
                } else {
                    stIdx = 0
                }

                let textLen = ed - st
                if textLen > 0 {
                    var index = MLXArray(0 ..< textLen).reshaped([1, textLen])
                    index = broadcast(index, to: [3, textLen])
                    index = index + MLXArray(stIdx)
                    llmPosIdsList.append(index)
                }

                var tIndex = MLXArray(0 ..< llmGridT).reshaped([llmGridT, 1])
                tIndex = broadcast(tIndex, to: [llmGridT, llmGridH * llmGridW])
                tIndex = tIndex.flattened()

                var hIndex = MLXArray(0 ..< llmGridH).reshaped([1, llmGridH, 1])
                hIndex = broadcast(hIndex, to: [llmGridT, llmGridH, llmGridW])
                hIndex = hIndex.flattened()

                var wIndex = MLXArray(0 ..< llmGridW).reshaped([1, 1, llmGridW])
                wIndex = broadcast(wIndex, to: [llmGridT, llmGridH, llmGridW])
                wIndex = wIndex.flattened()

                let visualPosIds = stacked([tIndex, hIndex, wIndex]) + MLXArray(textLen + stIdx)
                llmPosIdsList.append(visualPosIds)

                st = ed + llmGridT * llmGridH * llmGridW
            }

            if st < inputTokens.count {
                let stIdx: Int
                if let lastArray = llmPosIdsList.last {
                    stIdx = lastArray.max().item(Int.self) + 1
                } else {
                    stIdx = 0
                }

                let textLen = inputTokens.count - st
                var tIndex = MLXArray(0 ..< textLen).reshaped([1, textLen])
                tIndex = broadcast(tIndex, to: [3, textLen])
                llmPosIdsList.append(tIndex + MLXArray(stIdx))
            }

            if !llmPosIdsList.isEmpty {
                var llmPositions = concatenated(llmPosIdsList, axis: 1)
                if positionOffset != 0 {
                    llmPositions = llmPositions + MLXArray(Int32(positionOffset))
                }

                let expandedMask = broadcast(
                    mask[batchIdx, 0...][.newAxis, .newAxis, 0...], to: [3, 1, seqLength])
                let expandedPositions = llmPositions[0..., .newAxis, 0...]
                let newPositions = `where`(
                    expandedMask, expandedPositions,
                    positionIds[0..., batchIdx ..< batchIdx + 1, 0...])

                positionIds = newPositions

                let maxPosId = llmPositions.max().item(Int.self)
                mropePositionDeltas.append(maxPosId + 1 - inputTokens.count)
            }
        }

        let deltas: MLXArray
        if mropePositionDeltas.isEmpty {
            deltas = MLXArray.zeros([batchSize], dtype: .int32)
        } else {
            deltas = MLXArray(mropePositionDeltas.map { Int32($0) })
        }
        return (positionIds, deltas)
    }
}
