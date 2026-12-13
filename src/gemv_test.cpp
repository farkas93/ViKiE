// =============================================================================
// ViKiE M0: GEMV correctness + throughput harness.
//
// Verifies the GPU `gemv_f32` kernel against a CPU reference on random inputs,
// then benchmarks effective GFLOP/s across a size sweep.
//
// Build (on a machine with a Vulkan 1.3 GPU, CMake >= 3.26, GCC 13+/Clang 17+,
// slangc on PATH):
//   cmake -B build && cmake --build build -j8
//   ./build/gemv_test
// =============================================================================

#include <vkrt/eval.hpp>
#include "gemv_f32_spv.hpp" // generated at build time from kernels/gemv.slang

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

// Naive CPU reference: out[m] = dot(W[m,:], x), accumulated in double.
void gemv_cpu_ref(std::span<const float> w, std::uint32_t M, std::uint32_t K,
                  std::span<const float> x, std::span<double> out) {
    for (std::uint32_t m = 0; m < M; ++m) {
        double acc = 0.0;
        for (std::uint32_t k = 0; k < K; ++k) {
            acc += static_cast<double>(w[m * K + k]) * x[k];
        }
        out[m] = acc;
    }
}

// Largest absolute deviation between GPU float result and CPU double reference,
// normalized by the reference magnitude to keep the tolerance scale-free.
double max_rel_err(std::span<const float> gpu, std::span<const double> ref) {
    double worst = 0.0;
    for (std::size_t i = 0; i < gpu.size(); ++i) {
        const double scale = std::fmax(1.0, std::fabs(ref[i]));
        worst = std::fmax(worst, std::fabs(static_cast<double>(gpu[i]) - ref[i]) / scale);
    }
    return worst;
}

struct FillResult {
    std::vector<float> w;
    std::vector<float> x;
};

FillResult make_random(std::uint32_t M, std::uint32_t K, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    FillResult r;
    r.w.resize(static_cast<std::size_t>(M) * K);
    r.x.resize(K);
    for (float& v : r.w) v = dist(rng);
    for (float& v : r.x) v = dist(rng);
    return r;
}

// One verified GPU evaluation of W * x through vkrt::eval (auto-staged).
bool gemv_gpu_eval(vkrt::ComputeDevice& dev, vkrt::ScratchArena& arena,
                   std::span<const float> w, std::uint32_t M, std::uint32_t K,
                   std::span<const float> x, std::span<float> out) {
    // One workgroup per row: M workgroups of 256 threads, wrapped at the 65535 x-limit.
    const vkrt::Grid grid = vkrt::Grid::linear_2d(M, 1u);
    return vkrt::eval(dev, arena, [&](vkrt::ArenaStager& stager) noexcept {
        kGemvF32.launch(dev, grid,
                        {.w = stager.in(w), .x = stager.in(x), .M = M, .K = K},
                        {.out = stager.out(out)});
    });
}

} // namespace

int main(int argc, char** argv) {
    const bool bench_only = argc > 1 && std::string(argv[1]) == "--bench";

    vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
    if (!dev) {
        std::fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        return 1;
    }
    std::printf("[vokie] GPU: %s (free VRAM: %.0f MiB)\n", dev.name().data(),
                static_cast<double>(dev.free_vram()) / (1024.0 * 1024.0));

    // Arena must hold the largest staged case: W (M*K*4 B) + x + out.
    vkrt::ScratchArena arena = dev.create_arena(128ULL << 20);

    if (!bench_only) {
        struct Case { std::uint32_t M, K; };
        const Case cases[]{{1u, 1u}, {7u, 3u}, {256u, 1024u}, {1024u, 4096u}, {4096u, 4096u}};
        for (const Case c : cases) {
            const FillResult data = make_random(c.M, c.K, 0xC0FFEEu + c.M * 31u + c.K);
            std::vector<double> ref(c.M);
            gemv_cpu_ref(data.w, c.M, c.K, data.x, ref);

            std::vector<float> gpu(c.M, std::numeric_limits<float>::quiet_NaN());
            if (!gemv_gpu_eval(dev, arena, data.w, c.M, c.K, data.x, gpu)) {
                std::fprintf(stderr, "[vokie] FAIL: eval() error at M=%u K=%u\n", c.M, c.K);
                return 1;
            }
            const double err = max_rel_err(gpu, ref);
            const bool ok = err < 1e-4;
            std::printf("[vokie] M=%-5u K=%-5u max_rel_err=%.3e %s\n", c.M, c.K, err,
                        ok ? "OK" : "FAIL");
            if (!ok) return 1;
        }
        std::printf("[vokie] correctness OK\n");
    }

    // Throughput sweep: repeated dispatches on persistent buffers, best of 3.
    struct BenchCase { std::uint32_t M, K; };
    const BenchCase bench[]{{512u, 4096u}, {2048u, 4096u}, {4096u, 4096u}, {8192u, 8192u}};
    for (const BenchCase b : bench) {
        const FillResult data = make_random(b.M, b.K, 0xBEEFu);

        vkrt::Buffer<float> gpu_w = dev.alloc_device<float>(static_cast<std::size_t>(b.M) * b.K);
        vkrt::Buffer<float> gpu_x = dev.alloc_device<float>(b.K);
        vkrt::Buffer<float> gpu_o = dev.alloc_device<float>(b.M);
        if (!gpu_w.upload(data.w) || !gpu_x.upload(data.x)) {
            std::fprintf(stderr, "[vokie] FAIL: upload at M=%u K=%u\n", b.M, b.K);
            return 1;
        }

        const vkrt::Grid grid = vkrt::Grid::linear_2d(b.M, 1u);
        constexpr int kIters = 50;
        double best_gflops = 0.0;
        for (int trial = 0; trial < 3; ++trial) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) {
                vkrt::Batch batch = dev.batch();
                GemvF32Args args{};
                args.input.w = gpu_w.addr();
                args.input.x = gpu_x.addr();
                args.input.M = b.M;
                args.input.K = b.K;
                args.output.out = gpu_o.addr();
                kGemvF32.launch(dev, grid, args);
            }
            const double secs = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            const double gflops = 2.0 * b.M * b.K * kIters / secs / 1e9;
            best_gflops = std::fmax(best_gflops, gflops);
        }

        // Spot-check the persistent-buffer path against the reference too.
        std::vector<float> out(b.M);
        std::vector<double> ref(b.M);
        if (!gpu_o.download(out)) {
            std::fprintf(stderr, "[vokie] FAIL: download at M=%u K=%u\n", b.M, b.K);
            return 1;
        }
        gemv_cpu_ref(data.w, b.M, b.K, data.x, ref);
        const double err = max_rel_err(out, ref);
        std::printf("[vokie] bench M=%-5u K=%-5u %7.1f GFLOP/s (max_rel_err=%.3e) %s\n",
                    b.M, b.K, best_gflops, err, err < 1e-4 ? "OK" : "FAIL");
        if (err >= 1e-4) return 1;
    }

    std::printf("[vokie] all good\n");
    return 0;
}