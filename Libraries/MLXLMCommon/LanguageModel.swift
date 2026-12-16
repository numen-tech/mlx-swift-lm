// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Abstract form of a model that processes language.
public protocol BaseLanguageModel: Module {
    /// Check whether the loaded tokenizer meets this model's requirements.
    /// The default implementation accepts any tokenizer.
    func validate(tokenizer: any Tokenizer) throws

    /// Serialized namespaces whose tensors this model never loads, such as the target model in
    /// a checkpoint that a drafter shares with it. The loader does not read them.
    ///
    /// Namespaces match whole dot-separated prefixes of the names before
    /// ``prepareCheckpoint(_:)``. The default is empty.
    var excludedCheckpointNamespaces: [String] { get }

    /// Normalize tensor names, values, and layer settings before loading the checkpoint.
    /// The default implementation calls ``sanitize(weights:metadata:)``.
    func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint

    /// Optionally preprocess the weights and modify / remove values as needed.
    /// Errors propagate to the checkpoint loader.
    func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray]

    /// Optionally preprocess the weights with access to safetensor metadata.
    ///
    /// The default implementation forwards to ``sanitize(weights:)``.
    /// Models can override this to inspect metadata (e.g. check `metadata["format"] == "mlx"`)
    /// and skip or customize sanitization accordingly.
    func sanitize(weights: [String: MLXArray], metadata: [String: String]) throws -> [String:
        MLXArray]
}

/// Weight files a model needs that no naming convention or `model.safetensors.index.json`
/// selects.
///
/// A checkpoint can ship weights in a file that neither the conventional `model*.safetensors`
/// names nor its own index cover: `jinaai/jina-reranker-v3-mlx` keeps its reranking head in
/// `projector.safetensors` and maps only the transformer shards in its index, so the head is
/// never read and the model fails to load. The reference implementation has the same gap and
/// closes it the same way -- the checkpoint's `rerank.py` loads that file by name.
///
/// Conform a model to this protocol to name those files. Being explicit rather than widening
/// the selection is what keeps unrelated weights out: a stray tensor whose name a model's
/// `sanitize(weights:)` rewrites is loaded silently rather than reported.
public protocol AdditionalWeightFilesProviding {
    /// File names, relative to the model directory.
    ///
    /// They are loaded after the selected weight files, so a file that is already selected is
    /// not loaded twice, and names that are not present are ignored.
    var additionalWeightFiles: [String] { get }
}

/// Optional metadata a model wants written into converted safetensors.
///
/// Model-specific metadata lets future loaders distinguish transformed MLX-native
/// checkpoints from original upstream checkpoints without relying only on tensor shapes.
public protocol ModelConversionMetadataProvider {
    var modelConversionMetadata: [String: String] { get }
}

extension BaseLanguageModel {
    public func validate(tokenizer: any Tokenizer) throws {}

    public var excludedCheckpointNamespaces: [String] { [] }

    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint
        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        return checkpoint
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) throws -> [String:
        MLXArray]
    {
        try sanitize(weights: weights)
    }
}

/// Removes checkpoint tensors owned by an `lm_head` module when the model uses its token
/// embedding as the output projection instead.
///
/// Quantized linear layers carry parameters in addition to `weight` (for example `scales`
/// and `biases`). Filtering by the module path keeps those parameters from being loaded into
/// the absent head. Matching a complete path component also supports weights that have already
/// been namespaced by a wrapper model without affecting similarly named modules.
package func filterLMHeadWeights(
    from weights: [String: MLXArray], tiedWordEmbeddings: Bool
) -> [String: MLXArray] {
    guard tiedWordEmbeddings else { return weights }

    return weights.filter { key, _ in
        !key.split(separator: ".").contains("lm_head")
    }
}

/// Time/Height/Width struct to represent information about input images.
public struct THW: Sendable {

    public let t: Int
    public let h: Int
    public let w: Int

    public init(_ t: Int, _ h: Int, _ w: Int) {
        self.t = t
        self.h = h
        self.w = w
    }

    public var values: (Int, Int, Int) {
        (t, h, w)
    }

    public var product: Int { t * h * w }
}

/// Representation of ``LanguageModel`` input.
///
/// This can contain text (tokens), prepared images (`MLXArray`), or other media as
/// needed. ``LMInput`` is produced by ``UserInputProcessor`` in response
/// to ``UserInput``.
///
/// The ``ModelContext`` holds the ``UserInputProcessor`` associated with a
/// ``LanguageModel``.
public struct LMInput {
    public let text: Text
    public let image: ProcessedImage?
    public let video: ProcessedVideo?
    public let audio: ProcessedAudio?
    public let multimodalTokenTypes: MLXArray?

    /// Representation of tokenized input text.
    public struct Text {

        /// input token array
        public let tokens: MLXArray

        /// optional mask array
        public let mask: MLXArray?

        public init(tokens: MLXArray, mask: MLXArray? = nil) {
            self.tokens = tokens
            self.mask = mask
        }

        public subscript(
            indices: MLXArrayIndex..., stream stream: StreamOrDevice = .default
        ) -> Text {
            Text(tokens: tokens[indices, stream: stream], mask: mask?[indices, stream: stream])
        }

        public subscript(
            text indices: MLXArrayIndex..., stream stream: StreamOrDevice = .default
        ) -> Text {
            Text(tokens: tokens[indices, stream: stream], mask: mask)
        }

        /// Per-batch sequence lengths derived from the optional attention mask.
        ///
        /// Summed on the host from the mask's own storage (`MLXArray.hostIntegers`): a model
        /// reads this in the middle of its prefill, and a device-side reduction read back there
        /// is a wait on the GPU whose result is garbage when the system refused the work.
        public var sequenceLengths: [Int]? {
            if let mask {
                let values = mask.hostIntegers
                guard mask.ndim > 1, mask.dim(-1) > 0 else { return [values.reduce(0, +)] }
                let width = mask.dim(-1)
                return stride(from: 0, to: values.count, by: width).map {
                    values[$0 ..< $0 + width].reduce(0, +)
                }
            }
            guard tokens.ndim == 2 else { return nil }
            return Array(repeating: tokens.dim(1), count: tokens.dim(0))
        }

        /// `true` when the mask hides at least one position.
        ///
        /// A missing mask and an integer or boolean all-ones mask both attend to every
        /// token, so a token-only suffix is equivalent to them. Floating-point masks
        /// may be additive, so they always count as padding.
        package var carriesPaddingMask: Bool {
            guard let mask else { return false }
            guard !mask.dtype.isFloatingPoint else { return true }
            // Read from the mask's own storage, as `sequenceLengths` is.
            return !mask.hostIsOne.allSatisfy { $0 }
        }

        /// Number of logical sequence positions consumed by one model call.
        /// Batch dimensions do not duplicate the shared cache timeline.
        @inline(__always)
        package var cacheSequenceLength: Int {
            tokens.ndim == 0 ? 0 : tokens.dim(-1)
        }
    }

    /// Representation of prepared input image(s).
    public struct ProcessedImage {

        /// Concatenated pixels from one or more images
        public let pixels: MLXArray
        /// Optional per-patch position ids for encoder-free vision embedders.
        public let positionIds: MLXArray?
        /// Time, height, and width of the images
        public let frames: [THW]?

        public init(
            pixels: MLXArray, positionIds: MLXArray? = nil, frames: [THW]? = nil
        ) {
            self.pixels = pixels
            self.positionIds = positionIds
            self.frames = frames
        }
    }

    /// Representation of prepared input video(s).
    /// For now, this is virtually identical to ProcessedImage.
    public struct ProcessedVideo {

        public let pixels: MLXArray
        public let positionIds: MLXArray?
        public let frames: [THW]?

        public init(
            pixels: MLXArray, positionIds: MLXArray? = nil, frames: [THW]? = nil
        ) {
            self.pixels = pixels
            self.positionIds = positionIds
            self.frames = frames
        }
    }

    /// Representation of prepared audio features.
    public struct ProcessedAudio {
        public let features: MLXArray
        public let mask: MLXArray?

        public init(features: MLXArray, mask: MLXArray? = nil) {
            self.features = features
            self.mask = mask
        }

        public init(samples: MLXArray) {
            self.init(features: samples)
        }
    }

    public init(tokens: MLXArray, mask: MLXArray? = nil) {
        self.init(text: .init(tokens: tokens, mask: mask))
    }

    public init(
        text: LMInput.Text,
        image: LMInput.ProcessedImage? = nil,
        video: LMInput.ProcessedVideo? = nil,
        audio: LMInput.ProcessedAudio? = nil
    ) {
        self.init(
            text: text,
            image: image,
            video: video,
            audio: audio,
            multimodalTokenTypes: nil)
    }

    public init(
        text: LMInput.Text,
        image: LMInput.ProcessedImage? = nil,
        video: LMInput.ProcessedVideo? = nil,
        audio: LMInput.ProcessedAudio? = nil,
        multimodalTokenTypes: MLXArray?
    ) {
        self.text = text
        self.image = image
        self.video = video
        self.audio = audio
        self.multimodalTokenTypes = multimodalTokenTypes
    }
}

/// Validate the shape shared by block-diffusion streaming and return the logical
/// prompt positions selected by an optional attention mask. A `nil` result means
/// every prompt position is valid and no gather is needed.
package func blockDiffusionPromptIndices(
    mask: MLXArray?, sequenceLength: Int, batchSize: Int, modelName: String
) throws -> MLXArray? {
    guard batchSize == 1 else {
        throw GenerateError.unsupportedBatchSize(modelName: modelName, batchSize: batchSize)
    }
    guard let mask else { return nil }

    let values = mask.asType(.bool).flattened().asArray(Bool.self)
    guard values.count == sequenceLength else {
        throw GenerateError.invalidAttentionMask(
            "expected \(sequenceLength) values for a batch-one prompt, got \(values.count).")
    }
    guard values.contains(true) else {
        throw GenerateError.invalidAttentionMask("the prompt cannot be entirely masked.")
    }
    guard values.contains(false) else { return nil }

    return MLXArray(
        values.enumerated().compactMap { index, isValid in
            isValid ? Int32(index) : nil
        })
}

/// ``LanguageModel`` step output. This is consumed internally
/// by the ``TokenIterator``.
public struct LMOutput {

    /// logits (one hot vector of probabilities for tokens)
    public let logits: MLXArray

    /// optional ``State`` to carry forward into the next step
    public let state: State?

    /// typed key for use in ``State``
    public struct Key<T>: Identifiable, Sendable {
        public let id: String

        public init(_ id: String) {
            self.id = id
        }
    }

    /// Dictionary of typed ``Key`` to carry state between steps.
    public struct State {
        private var contents: [String: Any]

        public init() {
            self.contents = [:]
        }

        init(serializedArrays: [String: MLXArray]) {
            self.contents = serializedArrays.mapValues { $0 as Any }
        }

        func serializedArrays() throws -> [String: MLXArray] {
            var arrays: [String: MLXArray] = [:]
            for (key, value) in contents {
                guard let array = value as? MLXArray else {
                    throw SerializationError.unsupportedValue(
                        key: key, type: String(describing: type(of: value)))
                }
                arrays[key] = array
            }
            return arrays
        }

        public subscript<T>(_ key: Key<T>) -> T? {
            get {
                contents[key.id] as? T
            }
            set {
                contents[key.id] = newValue
            }
        }

        /// Whether this state currently carries any model-owned values.
        /// Package code uses this to avoid persisting a non-nil shell after
        /// transient iterator exchange keys have been removed.
        package var isEmpty: Bool { contents.isEmpty }

        enum SerializationError: LocalizedError {
            case unsupportedValue(key: String, type: String)

            var errorDescription: String? {
                switch self {
                case .unsupportedValue(let key, let type):
                    "LMOutput.State key '\(key)' contains unsupported value type '\(type)'"
                }
            }
        }
    }

    public init(logits: MLXArray, state: LMOutput.State? = nil) {
        self.logits = logits
        self.state = state
    }
}

/// The result of the call to ``LanguageModel/prepare(_:cache:state:prefill:)``
public enum PrepareResult {
    /// tokens to process by the ``TokenIterator``
    case tokens(LMInput.Text)

    /// logits representing the next token
    case logits(LMOutput)
}

/// Feature flags that describe generation behavior supported by a language model.
public struct LMModelCapabilities: OptionSet, Sendable {
    public let rawValue: Int

    public init(rawValue: Int) {
        self.rawValue = rawValue
    }

    public static let blockDiffusion = Self(rawValue: 1 << 0)
}

/// Interface for all Language Models (e.g. LLM, VLM).
///
/// The language model is typically called by the ``TokenIterator`` and it:
///
/// - consumes the ``LMInput``
/// - calls ``prepare(_:cache:state:prefill:)`` to initialize the KVCache and consume the prompt
/// - calls ``callAsFunction(_:cache:state:)-9kuvf`` for each token, producing an ``LMOutput``
/// - the ``TokenIterator`` accumulates this information into a ``GenerateResult``
public protocol LanguageModel: BaseLanguageModel, ChatConventionsProviding {

    /// Build derived state after checkpoint or adapter topology updates and
    /// before the model is used for inference.
    ///
    /// Implementations may materialize arrays or replace storage-sharing
    /// module views. The library invokes this lifecycle hook while it has
    /// exclusive access to the model; inference calls must remain read-only.
    func prepare() throws

    /// Feature flags that describe generation behavior supported by the model.
    var capabilities: LMModelCapabilities { get }

    /// Prepare the cache state and consume the ``LMInput``.
    ///
    /// `state` is the ``LMOutput/state`` a caller carried over from earlier
    /// evaluation against the same `cache` — present when `cache` is already
    /// warm (a multi-turn chat, a tool-call restart, a restored prompt
    /// cache). Models that keep per-call positional state (e.g. the M-RoPE
    /// `ropeDeltas` of the Qwen VLM families) use it to anchor the new
    /// tokens' positions at the cache offset; models without such state can
    /// ignore it. In the typical cold call it is `nil`.
    ///
    /// This can return:
    /// - ``PrepareResult/tokens(_:)`` if the caller should evaluate the (remaining) tokens normally
    /// - ``PrepareResult/logits(_:)`` to produce the next token from the prompt
    ///
    /// Implementations that chunk the prompt should drive the loop with
    /// ``PrefillParameters/forEachChunk(total:reserving:defaultStepSize:maximumStepSize:_:)``,
    /// which owns cancellation, pooling, buffer cache clearing, and per-chunk
    /// progress. An implementation returning `.logits` owns its whole
    /// ``PrefillParameters/progress`` sequence, including the terminal
    /// `(total, total)`; one returning `.tokens` reports only its own chunks —
    /// the iterator that evaluates the remainder completes the sequence.
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    )
        throws -> PrepareResult

    /// Primary entry point to produce a step (single token) from the model
    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput

    /// Evaluate all input positions when only the final position's logits are needed.
    ///
    /// Implementations may omit earlier logit rows, but must preserve cache updates and
    /// output state. The default uses the regular forward. Scoring and speculative
    /// verification must use the regular forward when they need multiple positions.
    func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput

    /// Models may implement this simplified interface if they do not produce any ``LMOutput/State``
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray

    /// Create a new array of ``KVCache`` appropriate for this model.
    ///
    /// Implementations must honor ``GenerateParameters/maxKVSize`` for any
    /// attention layer that can be token-windowed. Hybrid attention / state-space
    /// models apply the limit to attention caches only (see
    /// ``makeAttentionKVCache(parameters:)``).
    ///
    /// - Throws: ``KVCacheConfigurationError`` when the request or a model-defined
    ///   cache size is invalid.
    ///
    /// Automatic implementation if self implements ``KVCacheDimensionProvider``.
    func newCache(parameters: GenerateParameters?) throws -> [KVCache]

    /// Authoritative planned status of the cache ``newCache(parameters:)`` produces.
    ///
    /// Use this from ``ModelContainer`` / ``ChatSession`` (or directly on the model)
    /// to inspect topology, requested capacity, and strategy compatibility without
    /// allocating or casting probe caches in application code.
    ///
    /// The default implementation derives the description from ``newCache(parameters:)``.
    /// Models may override with a zero-allocation declarative path, but must stay
    /// consistent with ``newCache(parameters:)``.
    func cacheStatus(parameters: GenerateParameters?) throws -> KVCacheStatus
}

/// Optional interface for text diffusion models that generate a block of tokens
/// at a time instead of predicting one next-token logit.
public protocol BlockDiffusionLanguageModel: LanguageModel {
    var diffusionCanvasLength: Int { get }
    var diffusionMinimumCanvasLength: Int { get }
    var diffusionMaxDenoisingSteps: Int { get }
    var diffusionEntropyBound: Float { get }
    var diffusionTemperatureMin: Float { get }
    var diffusionTemperatureMax: Float { get }
    var diffusionStabilityThreshold: Int { get }
    var diffusionConfidenceThreshold: Float { get }
    var diffusionVocabularySize: Int { get }
    var diffusionDefaultMaxTokens: Int? { get }
    var diffusionPrefersLogitsSelfConditioning: Bool { get }

    func prepareDiffusion(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws
    func acceptDiffusionTokens(_ tokens: MLXArray, cache: [KVCache], windowSize: Int?)
    func diffusionLogits(
        canvasTokens: MLXArray,
        cache: [KVCache],
        selfConditioningLogits: MLXArray?
    ) -> MLXArray
    func diffusionLogits(
        canvasTokens: MLXArray,
        cache: [KVCache],
        selfConditioningEmbeddings: MLXArray?
    ) -> MLXArray
    func diffusionSelfConditioningWeight() -> MLXArray?
    func diffusionSelfConditioningEmbeddings(logits: MLXArray, weight: MLXArray?) -> MLXArray
}

extension BlockDiffusionLanguageModel {
    public var diffusionMinimumCanvasLength: Int { 64 }
    public var diffusionTemperatureMin: Float { 0.4 }
    public var diffusionTemperatureMax: Float { 0.8 }
    public var diffusionStabilityThreshold: Int { 1 }
    public var diffusionConfidenceThreshold: Float { 0.005 }
    public var diffusionDefaultMaxTokens: Int? { nil }
    public var diffusionPrefersLogitsSelfConditioning: Bool { false }

    public func diffusionLogits(
        canvasTokens: MLXArray,
        cache: [KVCache],
        selfConditioningEmbeddings: MLXArray?
    ) -> MLXArray {
        diffusionLogits(
            canvasTokens: canvasTokens,
            cache: cache,
            selfConditioningLogits: selfConditioningEmbeddings)
    }

    public func diffusionSelfConditioningWeight() -> MLXArray? {
        nil
    }

    public func diffusionSelfConditioningEmbeddings(logits: MLXArray, weight: MLXArray?) -> MLXArray
    {
        logits
    }
}

extension LanguageModel {
    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        callAsFunction(input, cache: cache, state: state)
    }

    /// Most language models have no derived inference state to prepare.
    public func prepare() throws {}

    public var capabilities: LMModelCapabilities {
        var capabilities: LMModelCapabilities = []
        if self is any BlockDiffusionLanguageModel {
            capabilities.insert(.blockDiffusion)
        }
        return capabilities
    }

    @available(
        *, deprecated, renamed: "prepare(_:cache:state:prefill:)",
        message:
            "prefill now defaults to balanced chunking; use prefill.chunking = .remainder for the legacy chunk boundaries"
    )
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?
    ) throws -> PrepareResult {
        try prepare(input, cache: cache, state: state, prefill: .init(stepSize: windowSize))
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        let logits = callAsFunction(input.tokens, cache: cache)
        return .init(logits: logits)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        fatalError("callAsFunction(inputs:cache:) not implemented for \(Self.self)")
    }

    /// Default: classify the caches that ``newCache(parameters:)`` constructs.
    ///
    /// Empty caches allocate negligible state (no tensors until the first update),
    /// so this is always consistent with the runtime path. Prefer a declarative
    /// override only when construction itself is expensive.
    public func cacheStatus(parameters: GenerateParameters?) throws -> KVCacheStatus {
        let plan = try parameters?.kvCachePlan() ?? .disabled
        return KVCacheStatus(
            cache: try newCache(parameters: parameters),
            plan: plan,
            phase: .planned)
    }
}

/// Optional protocol that can be implemented by ``LanguageModel`` and will
/// provide an automatic implementation of ``LanguageModel/newCache(parameters:)``
public protocol KVCacheDimensionProvider {
    var kvHeads: [Int] { get }
}

extension LanguageModel where Self: KVCacheDimensionProvider {
    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        // Create one cache per layer (kvHeads.count = number of layers)
        // The number of heads per layer (kvHeads[i]) is not used for cache creation
        let numLayers = kvHeads.count
        return try (0 ..< numLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    // Note: do not specialize ``cacheStatus(parameters:)`` here. Hybrid models
    // commonly conform to ``KVCacheDimensionProvider`` while overriding ``newCache``;
    // a kvHeads-based default would mis-report those layouts. The base
    // ``LanguageModel`` implementation classifies the caches ``newCache`` builds.
}

/// Optional capability for language models whose forward pass is a final-hidden-state
/// stack followed by a vocabulary projection.
///
/// Callers can select positions before projecting, for example to score only the last
/// token of each row. The model keeps ownership of normalization, masking, and the cache;
/// pass ragged batches through ``withPreparedCache(_:lengths:_:)`` as for any forward pass.
package protocol HiddenStateLanguageModel: LanguageModel {
    /// Returns final, normalized hidden states `[batch, sequence, hidden]`.
    func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray

    /// Projects hidden states `[..., hidden]` to vocabulary logits `[..., vocabulary]`.
    ///
    /// Include any logit scaling or soft-capping, so that projecting all positions gives the
    /// same logits as ``LanguageModel/callAsFunction(_:cache:)``.
    func projectLogits(_ hiddenStates: MLXArray) -> MLXArray
}

extension MLXArray {
    /// The values of this array as host integers, read from its own storage without building an
    /// MLX operation (a dtype conversion such as `asArray(Int.self)` on an `int32` array is a
    /// device-side cast, evaluated and waited for). A floating-point value truncates toward
    /// zero, as a cast to an integer dtype does.
    ///
    /// For what a forward pass reads on the host: token ids, a padding mask, a stored scalar.
    /// A pass must not branch on a value the GPU computed. A host read of one commits a command
    /// buffer and waits for it; when the system refuses that buffer (iOS revokes GPU submission
    /// once the app is in the background) the caller's scoped MLX error handler returns, the
    /// read hands back an unwritten buffer, and the range, index or count built from it traps.
    /// So the arrays read this way must hold host data: built from Swift values, not computed.
    package var hostIntegers: [Int] {
        func truncated<F: BinaryFloatingPoint>(_ value: F) -> Int {
            Int(exactly: value.rounded(.towardZero)) ?? 0
        }
        switch dtype {
        case .int32: return asArray(Int32.self).map { Int($0) }
        case .int64: return asArray(Int64.self).map { Int($0) }
        case .uint32: return asArray(UInt32.self).map { Int($0) }
        case .uint64: return asArray(UInt64.self).map { Int(truncatingIfNeeded: $0) }
        case .int16: return asArray(Int16.self).map { Int($0) }
        case .uint16: return asArray(UInt16.self).map { Int($0) }
        case .int8: return asArray(Int8.self).map { Int($0) }
        case .uint8: return asArray(UInt8.self).map { Int($0) }
        case .bool: return asArray(Bool.self).map { $0 ? 1 : 0 }
        case .float32: return asArray(Float.self).map(truncated)
        case .float64: return asArray(Double.self).map(truncated)
        default: return asType(.float32).asArray(Float.self).map(truncated)
        }
    }

    /// Whether each value of this array equals one, read from its own storage: the host form of
    /// `self .== 1` on a padding mask. A floating-point value is compared as it is (1.5 is not
    /// one), where `hostIntegers` would truncate it.
    package var hostIsOne: [Bool] {
        switch dtype {
        case .float32: asArray(Float.self).map { $0 == 1 }
        case .float64: asArray(Double.self).map { $0 == 1 }
        case .bool: asArray(Bool.self)
        case .float16, .bfloat16, .complex64: asType(.float32).asArray(Float.self).map { $0 == 1 }
        default: hostIntegers.map { $0 == 1 }
        }
    }

    /// An all-ones padding mask of shape `[1, count]` built from Swift values. A processor's mask
    /// is read on the host during the prefill (`hostIsOne`, `LMInput.Text.sequenceLengths`), so it
    /// must hold host data: `ones(like:)` cast on the device is first evaluated at that read.
    package static func hostOnesMask(count: Int, dtype: DType = .int8) -> MLXArray {
        switch dtype {
        case .int8: MLXArray([Int8](repeating: 1, count: count), [1, count])
        case .int32: MLXArray([Int32](repeating: 1, count: count), [1, count])
        case .bool: MLXArray([Bool](repeating: true, count: count), [1, count])
        case .float32: MLXArray([Float](repeating: 1, count: count), [1, count])
        default: ones([1, count]).asType(dtype)
        }
    }
}
