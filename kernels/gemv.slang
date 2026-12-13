// =============================================================================
// ViKiE M0: "Hello matmul" - single-precision GEMV on the GPU.
//
//   out[m] = dot(W[m, :], x)   for W of shape [M, K] (row-major)
//
// One workgroup (256 threads) computes one output row:
//   1. Each thread strides over K, accumulating W[m,k] * x[k].
//   2. Partial sums are reduced in groupshared memory (tree reduction).
//   3. Thread 0 writes the result.
//
// At build time, CMake compiles this to SPIR-V and `spv_header_gen` generates
// "gemv_f32_spv.hpp" with the matching C++ structs (`GemvF32In`, `GemvF32Out`)
// and the callable kernel object `kGemvF32`.
// =============================================================================

static const uint kThreadsPerGroup = 256u;

// Workgroup-shared scratch for the tree reduction (global scope: Slang does not
// allow `groupshared` on function-local variables).
groupshared float partial[kThreadsPerGroup];

// Read-only inputs (push constants, checked at build time to be <= 160 B total).
public struct GemvF32In {
    public float* w; // [M, K] row-major weight matrix
    public float* x; // [K] input vector
    public uint M;   // number of rows
    public uint K;   // row length
};

// Writable output: one dot product per row.
public struct GemvF32Out {
    public float* out; // [M]
};

[shader("compute")][numthreads(256, 1, 1)]
void gemv_f32(uint3 group_id : SV_GroupID,
              uint local_id  : SV_GroupIndex,
              uniform GemvF32In input,
              uniform GemvF32Out output) {
    // One workgroup per row; wrap x at 65535 like the vkrt demo grid mapping.
    let row = group_id.y * 65535u + group_id.x;
    if (row >= input.M) return; // whole workgroup exits together; barrier-safe.

    // Strided accumulation over K.
    float acc = 0.0f;
    for (uint k = local_id; k < input.K; k += kThreadsPerGroup) {
        acc += input.w[row * input.K + k] * input.x[k];
    }

    // Tree reduction in groupshared memory.
    partial[local_id] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = kThreadsPerGroup / 2u; s > 0u; s >>= 1u) {
        if (local_id < s) {
            partial[local_id] += partial[local_id + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (local_id == 0u) {
        output.out[row] = partial[0];
    }
}