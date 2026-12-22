# Hardware and environment

Facts for a single 16 GB NVIDIA GPU on Windows or Linux. Host names, install paths and measured speeds belong in `TRAINWRIGHT_HOME` (`setup.md`, `hosts.json`), never here.

## Blackwell (RTX 50 series, sm_120)

- Needs PyTorch built for CUDA 12.8 or newer; older builds stop with `no kernel image is available for execution on the device`.
- Install the version your trainer names, from the index it names. The indexes do not carry every version: on 2026-12-22 the Windows wheels ended at PyTorch 2.11.0 on `cu128` and 2.14.1 on `cu130`, and 2.16.0 was only on `cu132` and `cu134`. ai-toolkit asks for `torch==2.13.0` from `https://download.pytorch.org/whl/cu130`, sd-scripts for 2.8.0 with CUDA 12.8 on these cards, musubi-tuner for 2.6 or newer.
- Check: `python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"` must list `sm_120`. Check again after every install: `pip install unsloth` once put a CPU build in its place (L-020).
- Attention: use PyTorch **SDPA** (`--sdpa`, the default in most trainers). flash-attn has no Windows wheel; it would have to be compiled.
- bitsandbytes: its Windows builds for CUDA 12.8 and 13.0-13.5 contain `sm120`, those for 12.4-12.6 do not.
- Triton on Windows: `pip install triton-windows`; needed for torch.compile and some fused kernels.

## Memory levers on 16 GB (in order)

1. Quantize the frozen base: `quant: auto` takes ai-toolkit's default for the model, fp8 in the other image and video trainers, 4-bit for LLMs.
2. Gradient checkpointing.
3. Batch 1 with gradient accumulation.
4. Cache latents and text-encoder outputs.
5. Block swap or layer offload (costs RAM and speed). For a LoRA the base is frozen, so its blocks need no copy back:
   - musubi-tuner and sd-scripts: `--blocks_to_swap N --block_swap_h2d_only` with `--gradient_checkpointing` (required). The default ring of 2 loads the next block while one computes; `--block_swap_ring_size 1` uses the least memory and waits for every copy. CUDA only, not for full fine-tunes; in sd-scripts not for SD3 either (`sd3_train_network.py` stops with an error).
   - ai-toolkit: `layer_offloading: true` in the model config, with `layer_offloading_transformer_percent` (0-1). Its UI marks layer offloading as experimental.
   - It costs little only while a block computes longer than it takes to copy. In a synthetic test (frozen blocks, random data; no real trainer was run), streaming with the next block preloaded cost little at high token counts and much at low ones; without preloading it cost more at high token counts. So keep it for high resolutions and long clips, and on small inputs swap as few blocks as fit.
   - Under Windows, pinned memory counts against shared GPU memory; if a run slows down, try it without `--use_pinned_memory_for_block_swap`. In sd-scripts that flag does nothing without `--block_swap_h2d_only`. <!-- harvestwright: sion971-ace-step-studio https://github.com/ACE-Music/ACE-Step-1.5/discussions/1371 tier - 2026-12-22 -->
6. Lower resolution or frame count.

## Running

- Training holds the GPU for hours. Find an idle host first (labwright `lw.py status`), queue behind a busy one, never stop another job, and keep render queues empty during a run.
- Launch long runs detached and log to a file; a session may see no output for hours.
- When the GPU host also runs ComfyUI, put the training on ComfyUI's queue instead of beside it: copy `comfyui/trainwright_nodes` into ComfyUI's `custom_nodes`, restart ComfyUI once while its queue is empty, write a job file (`{"name", "log", "steps": [{"cwd", "cmd": [argv], "env"}]}`) and queue a one-node API workflow `{"1": {"class_type": "TrainwrightJob", "inputs": {"job_file": "<path>"}}}` to `/prompt`. The node unloads ComfyUI's models, runs the steps in order, logs to the job's log, and fails on a non-zero exit; renders queued later wait their turn. Make `tw.py run ...` the command of a step, so that the gates and the record stay in place.
- A job file starts commands, and anyone who reaches ComfyUI's port can store a file in its folders. The node therefore refuses job files on a network share or inside ComfyUI's own folders. Set `TRAINWRIGHT_JOBS` to a folder in ComfyUI's environment to allow that one only.
- Smoke run first: `tw.py rerun <recipe> <name>-smoke --steps 5`, then `config` and `run` that copy. `run --dry` shows the command and the gates without starting.
- Disk: checkpoints every 100 steps add up (a 6B-base LoRA save is tens to hundreds of MB); check the free-space floor before a run (`tw.py check`).
- Apple Silicon: training mid-size diffusion bases ran out of MPS memory, so use the NVIDIA host for them. Unsloth trains LLMs on a Mac through MLX (not tried here).
