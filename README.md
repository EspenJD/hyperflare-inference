<p align="center">
  <img src="docs/images/hyperflare.png" alt="Flare — ASCII wordmark above a supermassive solar flare" width="912">
</p>

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

Hyperflare is a local inference server for NVIDIA SM120/SM121 GPUs, built for
long conversations, coding agents, and repeated tool use. Its goal is to make
the memory, bandwidth, and compute in workstations and compact systems such
as DGX Spark go further, while keeping generation responsive.

This is a research prototype, and is made available via open-source to enable
technical collaboration and collect early feedback.

## Hy4-flash EXL3 5.66bpw + Vision (SM120 Wave 10 Fork)

This fork extends HyperFlare `v0.5.0` (Helios) with full support for [`EspenJD/Hy4-flash-EXL3-5.66bpw`](https://huggingface.co/EspenJD/Hy4-flash-EXL3-5.66bpw) (220B MoE + Engram + DFly2 5-draft speculation + lossless BF16 Vision across 2× 96 GiB Blackwell GPUs):

- Native Rust 2×2 Vision image preprocessing + 3D M-RoPE (`HY4_IMAGE_PREPARATION` / `HY4_IMAGE_LAYOUT`)
- `<think:opensource>` reasoning parser and `<tool_calls:opensource>` argument-tag parser (`parse_eos`, strict tool grammar, 37-char tool IDs)
- Paired with [`EspenJD/hyperflare-recipes`](https://github.com/EspenJD/hyperflare-recipes) (`main`) and [`EspenJD/exllamav3`](https://github.com/EspenJD/exllamav3) (`main`, SM120 Waves 1–10 CUDA kernels)

> [!TIP]
> **Pre-exported runtime core + bundled `flare` binary:** For 2× 96 GiB SM120 GPUs, download [`EspenJD/Hy4-flash-EXL3-5.66bpw-FLARE`](https://huggingface.co/EspenJD/Hy4-flash-EXL3-5.66bpw-FLARE) (`--revision gb202-tp2`) to run immediately with zero Rust/Python/CUDA build.

### Build `flare`

```sh
# Option A: Docker image (pure Rust, ~167 MB runtime image)
docker build -t hyperflare:hy4 .

# Option B: Native Linux binary (Ubuntu 24.04)
sudo apt-get install -y build-essential cmake ninja-build nasm pkg-config protobuf-compiler libssl-dev liburing-dev
cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare
```

Export the runtime core with [`EspenJD/hyperflare-recipes`](https://github.com/EspenJD/hyperflare-recipes), then serve:

```sh
flare run ~/.cache/flare/cores/models/hy4/<version> \
  --offline --gpus 0,1 --host 0.0.0.0 --port 8445 --scheduler-policy srpt
```

The design rests on a few principles:

- **Embrace the standard PyTorch ecosystem at build time; serve from Rust.**
  Ignition uses PyTorch, Transformers, and FlashInfer/b12x to load models,
  tune kernels, compile forwards, and capture CUDA graphs into a runtime core.
  Helios, the Rust runtime, serves that core without Python. Compilation and
  graph capture finish before serving.

- **Build on the model ecosystem.** Reuse canonical model implementations
  wherever their dataflow fits, and specialize the parts that need different
  layouts or execution. Model development keeps the tools and libraries that
  make the Python ecosystem productive.

- **Make memory and state explicit.** Plan buffers and execution capacities
  ahead of time. Treat conversation state—including recurrent state alongside
  KV caches—as a whole, so reuse, branching, and resuming preserve it correctly.

- **Keep the runtime small and shared.** Model recipes own model computation;
  the runtime owns scheduling, cache storage, and request handling. Core
  Ignition in this repository provides the recipe-free preparation library and
  CLI runner; official model recipes and reusable b12x model components live in
  [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
  A focused hardware and kernel stack keeps those boundaries manageable.

[vLLM](https://docs.vllm.ai/en/latest/) covers a much broader range of models,
hardware, and deployment patterns. Hyperflare trades that breadth for a focused
serving contract around selected models and local workloads. Hyperflare is not, and
will never be, a replacement for production inference engines like vLLM.

Think of Hyperflare as a specialized option when its hardware and model coverage
fit your machine.

Start with [model preparation and serving](docs/model-preparation.md) and the
official model recipes in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
For native Windows development and serving prebuilt model cores, follow
[Windows serving](docs/windows.md#build-and-test-on-windows).
See the [CLI guide](docs/cli-design.md) for configuration and the
[core design](docs/core-design.md) for the architectural reasoning.

## Licensing and contributions

Hyperflare's project code is licensed under [Apache 2.0](LICENSE). Contributions
require the sign-off described in [CONTRIBUTING.md](CONTRIBUTING.md).
Third-party attributions are listed in [NOTICE](NOTICE); upstream terms remain
applicable to third-party code and assets.

The PyTorch-derived image resizing implementation in `helios/` retains the
[PyTorch BSD-style license](helios/licenses/PyTorch.txt), also distributed with
[Heliopause](heliopause/licenses/PyTorch.txt). The DeepSeek recipe assets in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
retain their MIT license. The
`heliopause/LICENSE` and `heliopause/NOTICE` symlinks refer to the root files for
Python package distribution.

Upstream chat templates are fetched with the model checkpoints and annotated
locally using bundled insertion patches. Gemma uses pinned Google sources.
The custom Kimi segmented renderer is included as project code. Downloaded
model assets and exported model cores retain their upstream terms; see
[frontend preparation](docs/model-development.md#sampling-and-frontend-metadata).
