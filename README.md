# ViKiE

**ViKiE** — short for *VKe* (**V**ulkan **k**ernel **e**ngine), spelled up so it's a name you can say ("Vicky").

**A learning project: an LLM inference engine built on [vkslang](https://github.com/dgrat/vkslang)** — CUDA-like C++23 compute on Vulkan 1.3 + Slang.

The goal is not to beat llama.cpp, but to understand from the ground up what an inference engine actually consists of: model loading, quantized kernels, attention, KV cache, sampling, and serving — each built as a Slang kernel or C++23 component on top of `vkrt`/`vkstream`.

## Milestones

| # | Milestone | Status |
| - | --------- | ------ |
| M0 | Hello-matmul: f32 GEMV kernel + CPU-reference test + GFLOP/s harness | **in progress** |
| M1 | GGUF model loading + tokenizer, tiny dense model fully in VRAM | planned |
| M2 | Transformer forward pass in Slang (RMSNorm, RoPE, causal attention, SwiGLU), logits match HuggingFace | planned |
| M3 | KV cache + decode loop + greedy/temperature sampling + chat template | planned |
| M4 | Own quantization format end-to-end (quantizer script, dequant-in-kernel GEMV) | planned |
| M5 | `vkstream` weight streaming: run models larger than VRAM, compare vs llama.cpp mmap | planned |
| M6 | OpenAI-compatible server, wire into eliza-inference as an experimental profile | planned |

## Requirements

- C++23 compiler (GCC 13+ or Clang 17+)
- CMake >= 3.26
- Vulkan 1.3 SDK and a Vulkan 1.3 GPU
- `slangc` (Shader Slang) on PATH or in `~/.local/bin`

## Build & Run

```bash
git clone --recursive https://github.com/farkas93/ViKiE.git
cd ViKiE
cmake -B build && cmake --build build -j8
./build/gemv_test           # correctness vs CPU reference, then GFLOP/s sweep
./build/gemv_test --bench   # benchmark only
```

## Layout

```
kernels/            Slang compute kernels (compiled to SPIR-V, headers auto-generated)
src/                C++23 harnesses and (later) the engine
third_party/vkslang vkrt compute runtime + vkstream streaming/caching + Slang CMake toolchain
```

## Journal

Each milestone gets its own branch/PR; findings, surprises, and benchmark numbers are recorded in the commit messages and here as the project grows.