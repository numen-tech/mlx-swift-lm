import Foundation
import MLX
import MLXNN

/// A decoder layer that can fold its post-mixer residual add into the RMSNorm that reads it
/// (numen-tech/gemma4-qat#2178, item 2c).
///
/// Off by default. A host sets it before the layer's first forward pass, or calls
/// `invalidateCompiledTraces()` after it, because a compiled decode trace keeps the graph it was
/// traced with.
public protocol ResidualRMSNormFusing: AnyObject {
    var fusesResidualRMSNorm: Bool { get set }
}

/// `(x + r, rmsNorm(x + r, weight, eps))` as one dispatch.
///
/// The result is bit-identical to `let h = x + r; MLXFast.rmsNorm(h, weight: weight, eps: eps)`.
/// The sum is rounded to the activation dtype once, as the elementwise add rounds it. The norm then
/// runs MLX's own `rms_single_row` / `rms_looped` bodies (mlx `backend/metal/kernels/rms_norm.metal`)
/// over that rounded sum, with the same reads per thread, threadgroup size and reduction order.
///
/// The fused kernel takes only the case that `MLXFast.rmsNorm` runs as written: `x` and `r` of one
/// shape, `x`, `r` and a 1-D `weight` of one floating dtype, a last axis of at least 8 that matches
/// `weight`, on the GPU. Anything else returns the two ops unfused.
///
/// Limits (Apple GPUs, Metal only):
/// - The looped kernel's 1024-thread threadgroup matches mlx's `rms_looped` launch where that
///   pipeline's maximum is 1024. The bit-equality tests have run on an M3 Max only.
/// - The device check runs when a graph is built. A compiled trace that inlines this call keeps
///   the route it was traced with, so a caller that traces on the GPU and later replays the same
///   trace under a CPU default device must invalidate it first.
public func residualRMSNorm(
    _ x: MLXArray, _ r: MLXArray, weight: MLXArray, eps: Float
) -> (sum: MLXArray, normed: MLXArray) {
    func unfused() -> (sum: MLXArray, normed: MLXArray) {
        let h = x + r
        return (h, MLXFast.rmsNorm(h, weight: weight, eps: eps))
    }
    let dtype = x.dtype
    guard x.shape == r.shape, x.ndim >= 1, r.dtype == dtype, weight.dtype == dtype,
        weight.ndim == 1, weight.dim(0) == x.dim(-1),
        [.float16, .bfloat16, .float32].contains(dtype),
        // A row of fewer than 8 elements: MLX hands a small `w` to the kernel in the constant
        // address space, which the body below does not take.
        x.dim(-1) >= 8,
        // An empty input has nothing to fuse.
        x.size > 0,
        // A custom Metal kernel runs on the GPU only; MLXFast.rmsNorm has a CPU fallback.
        Device.defaultDevice().deviceType == .gpu
    else { return unfused() }
    let axis = x.dim(-1)
    let rows = x.size / axis
    let looped = axis > ResidualRMSNormKernels.loopedLimit
    let threadgroup: Int
    if looped {
        threadgroup = ResidualRMSNormKernels.loopedThreadgroup
    } else {
        // mlx `RMSNorm::eval_gpu`: the smallest whole number of simdgroups that covers the row
        // at `RMS_N_READS` elements per thread.
        let needed = (axis + ResidualRMSNormKernels.nReads - 1) / ResidualRMSNormKernels.nReads
        threadgroup = 32 * ((needed + 31) / 32)
    }
    // A grid wider than the kernel launch takes (an Int32) keeps the two ops.
    guard rows * threadgroup <= Int(Int32.max) else { return unfused() }
    let kernel = ResidualRMSNormKernels.shared.kernel(looped: looped, eps: eps)
    let out = kernel(
        [x, r, weight],
        template: [("T", dtype), ("AXIS", axis)],
        grid: (rows * threadgroup, 1, 1),
        threadGroup: (threadgroup, 1, 1),
        outputShapes: [x.shape, x.shape],
        outputDTypes: [dtype, dtype]
    )
    return (out[0], out[1])
}

/// `residualRMSNorm` through an `MLXNN.RMSNorm`: fused when the norm is exactly that class (a
/// subclass may compute something else), unfused otherwise.
public func residualRMSNorm(_ x: MLXArray, _ r: MLXArray, norm: RMSNorm) -> (
    sum: MLXArray, normed: MLXArray
) {
    guard type(of: norm) == RMSNorm.self else {
        let h = x + r
        return (h, norm(h))
    }
    return residualRMSNorm(x, r, weight: norm.weight, eps: norm.eps)
}

final class ResidualRMSNormKernels: @unchecked Sendable {
    static let shared = ResidualRMSNormKernels()

    /// mlx `kernels/defines.h`: `RMS_N_READS`, `RMS_LOOPED_LIMIT`.
    static let nReads = 4
    static let loopedLimit = 4096
    /// mlx launches `rms_looped` at its pipeline's `maxTotalThreadsPerThreadgroup`, 1024 on Apple
    /// GPUs. The reduction order depends on it, so the bit-equality tests pin this value.
    static let loopedThreadgroup = 1024

    private let lock = NSLock()
    private var kernels: [String: MLXFast.MLXFastKernel] = [:]

    /// One kernel per (variant, eps): `eps` is written into the source as its exact bit pattern,
    /// as mlx passes it, a `float`.
    func kernel(looped: Bool, eps: Float) -> MLXFast.MLXFastKernel {
        let bits = String(eps.bitPattern, radix: 16)
        let name = "numen_residual_rms_\(looped ? "looped" : "single")_\(bits)"
        lock.lock()
        defer { lock.unlock() }
        if let kernel = kernels[name] { return kernel }
        let kernel = MLXFast.metalKernel(
            name: name,
            inputNames: ["x", "res", "w"],
            outputNames: ["sum", "out"],
            source: Self.prologue(epsBits: bits) + (looped ? Self.loopedBody : Self.singleRowBody)
        )
        kernels[name] = kernel
        return kernel
    }

    private static func prologue(epsBits: String) -> String {
        """
            constexpr int N_READS = 4;
            constexpr int SIMD_SIZE = 32;
            const float eps = as_type<float>(0x\(epsBits)u);
            const uint axis_size = AXIS;
            uint gid = threadgroup_position_in_grid.x;
            uint lid = thread_position_in_threadgroup.x;
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;

            threadgroup float local_inv_mean[1];
            threadgroup float local_sums[SIMD_SIZE];

            size_t base = gid * size_t(axis_size) + lid * N_READS;

        """
    }

    /// mlx `rms_single_row`, reading `x + res` (rounded to T, and written to `sum`) for `x`.
    private static let singleRowBody = """
            float acc = 0;
            float thread_x[N_READS];
            if (lid * N_READS + N_READS <= axis_size) {
              for (int i = 0; i < N_READS; i++) {
                T h = x[base + i] + res[base + i];
                sum[base + i] = h;
                thread_x[i] = h;
                acc += thread_x[i] * thread_x[i];
              }
            } else {
              for (int i = 0; i < N_READS; i++) {
                if (lid * N_READS + i < axis_size) {
                  T h = x[base + i] + res[base + i];
                  sum[base + i] = h;
                  thread_x[i] = (float)h;
                } else {
                  thread_x[i] = 0;
                }
                acc += thread_x[i] * thread_x[i];
              }
            }
            acc = simd_sum(acc);
            if (simd_group_id == 0) {
              local_sums[simd_lane_id] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_lane_id == 0) {
              local_sums[simd_group_id] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_group_id == 0) {
              acc = simd_sum(local_sums[simd_lane_id]);
              if (simd_lane_id == 0) {
                local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + eps);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const device T* wl = w + lid * N_READS;
            if (lid * N_READS + N_READS <= axis_size) {
              for (int i = 0; i < N_READS; i++) {
                out[base + i] = wl[i] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
              }
            } else {
              for (int i = 0; i < N_READS; i++) {
                if ((lid * N_READS + i) < axis_size) {
                  out[base + i] = wl[i] * static_cast<T>(thread_x[i] * local_inv_mean[0]);
                }
              }
            }
        """

    /// mlx `rms_looped`, reading `x + res` (rounded to T; written to `sum` on the first pass and
    /// recomputed, the same value, on the second) for `x`.
    private static let loopedBody = """
            uint lsize = threads_per_threadgroup.x;
            float acc = 0;
            for (uint r = 0; r < axis_size; r += lsize * N_READS) {
              if (r + lid * N_READS + N_READS <= axis_size) {
                for (int i = 0; i < N_READS; i++) {
                  T h = x[base + i + r] + res[base + i + r];
                  sum[base + i + r] = h;
                  float xi = h;
                  acc += xi * xi;
                }
              } else {
                for (int i = 0; i < N_READS; i++) {
                  if ((r + lid * N_READS + i) < axis_size) {
                    T h = x[base + i + r] + res[base + i + r];
                    sum[base + i + r] = h;
                    float xi = h;
                    acc += xi * xi;
                  }
                }
              }
            }
            acc = simd_sum(acc);
            if (simd_group_id == 0) {
              local_sums[simd_lane_id] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_lane_id == 0) {
              local_sums[simd_group_id] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_group_id == 0) {
              acc = simd_sum(local_sums[simd_lane_id]);
              if (simd_lane_id == 0) {
                local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + eps);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const device T* wl = w + lid * N_READS;
            for (uint r = 0; r < axis_size; r += lsize * N_READS) {
              if (r + lid * N_READS + N_READS <= axis_size) {
                for (int i = 0; i < N_READS; i++) {
                  T h = x[base + i + r] + res[base + i + r];
                  out[base + i + r] = wl[i + r] * static_cast<T>(h * local_inv_mean[0]);
                }
              } else {
                for (int i = 0; i < N_READS; i++) {
                  if ((r + lid * N_READS + i) < axis_size) {
                    T h = x[base + i + r] + res[base + i + r];
                    out[base + i + r] = wl[i + r] * static_cast<T>(h * local_inv_mean[0]);
                  }
                }
              }
            }
        """
}
