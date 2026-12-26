"""trainwright nodes. TrainwrightLoraInputs records what reaches each layer of an image LoRA, for `tw.py merge`.
TrainwrightJob runs a training job on the ComfyUI queue so training waits its turn on the GPU:

A job file is JSON: {"name": str, "log": path, "steps": [{"cwd": path, "cmd": [argv...], "env": {..}}]}.
Steps run in order; any non-zero exit fails the node. ComfyUI models are unloaded first so the trainer gets the VRAM.

A job file starts commands, and ComfyUI's upload routes let anyone who reaches its port store a file. So a job file
on a network share, or anywhere inside ComfyUI's own folders, is refused. Set TRAINWRIGHT_JOBS to a folder to allow
job files from that folder only.
"""
import json
import os
import re
import subprocess
import time

import comfy.model_management as mm
import folder_paths


def inside(path, folder):
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:  # another drive
        return False


def real(path):
    return os.path.normcase(os.path.realpath(path))


def allowed(job_file):
    """The job file's real path, or PermissionError."""
    if str(job_file).replace("\\", "/").startswith("//"):
        raise PermissionError(f"trainwright: {job_file} is a network path; a job file has to be on this computer")
    path = real(job_file)
    if path.replace("\\", "/").startswith("//"):
        raise PermissionError(f"trainwright: {job_file} leads to a network path; a job file has to be on this computer")
    only = os.environ.get("TRAINWRIGHT_JOBS")
    if only and not inside(path, real(only)):
        raise PermissionError(f"trainwright: {job_file} is outside TRAINWRIGHT_JOBS ({only})")
    own = [folder_paths.base_path] + [getattr(folder_paths, f"get_{n}_directory")() for n in ("input", "output", "temp", "user")
                                      if hasattr(folder_paths, f"get_{n}_directory")]
    for folder in own:
        if inside(path, real(folder)):
            raise PermissionError(f"trainwright: {job_file} is inside ComfyUI's own folder {folder}, where an upload can put a file; keep job files elsewhere")
    return path


class TrainwrightJob:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"job_file": ("STRING", {"default": "path/to/job.json"})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("log_tail",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "trainwright"

    @classmethod
    def IS_CHANGED(cls, job_file):
        return time.time()  # always rerun when queued

    def run(self, job_file):
        path = allowed(job_file)
        with open(path, encoding="utf-8") as f:
            job = json.load(f)
        mm.unload_all_models()
        mm.soft_empty_cache()
        log_path = job.get("log") or os.path.splitext(path)[0] + ".log"
        with open(log_path, "a", encoding="utf-8", errors="replace") as log:
            log.write(f"\n=== {job.get('name', job_file)} start {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            for i, step in enumerate(job["steps"]):
                env = dict(os.environ)
                env.update(step.get("env", {}))
                env["PYTHONIOENCODING"] = "utf-8"
                log.write(f"--- step {i}: {' '.join(step['cmd'])}\n")
                log.flush()
                t0 = time.time()
                rc = subprocess.call(step["cmd"], cwd=step.get("cwd"), env=env, stdout=log, stderr=subprocess.STDOUT)
                log.write(f"--- step {i} exit {rc} in {time.time() - t0:.0f}s\n")
                log.flush()
                if rc != 0:
                    raise RuntimeError(f"trainwright job {job.get('name')} step {i} exited {rc}; log {log_path}")
            log.write(f"=== done {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        with open(log_path, encoding="utf-8", errors="replace") as f:
            tail = f.read()[-3000:]
        return {"ui": {"text": [tail]}, "result": (tail,)}


def lora_layers(tensors, key_map, shapes=None):
    """{layer name as `tw.py merge` reads it: (module, first input column, how many)} for every layer the LoRA's own way of
    naming can reach, and the set of those the LoRA really changes. key_map is ComfyUI's {LoRA name: weight or slice of it},
    shapes the model's {weight: its shape}: a LoRA of a smaller sister model has the same names and other sizes."""
    style = lambda k: re.match(r"(lora_unet_|lycoris_|lora_transformer_|[a-z_]+\.|)", k).group(1)  # noqa: E731
    pat = re.compile(r"\.(?:lora_(?:down|A)(?:\.default)?\.weight|lora\.down\.weight)$")
    # the end as ComfyUI's map wants it, the start as the file has it
    own = {pat.sub("", k) for k in tensors if pat.search(k)}
    lost = sorted(p for p in own if p not in key_map)
    if not own or lost:
        raise ValueError(f"trainwright: {len(lost)} of {len(own)} LoRA layers are not in this model{', e.g. ' + lost[0] if lost else ''}: "
                         "another base, or a file that is no plain LoRA")
    styles, found = {style(p) for p in own}, {}
    for name, to in key_map.items():
        if style(name) not in styles or (name not in own and "" in styles):
            continue
        weight, cut = (to, None) if isinstance(to, str) else (to[0], to[1])
        if weight.startswith("diffusion_model.") and weight.endswith(".weight"):
            start, count = (cut[1], cut[2]) if cut and cut[0] == 1 else (0, None)      # cut[0] is 0 for a slice of the output
            found[name] = (weight[len("diffusion_model."):-len(".weight")], start, count)
    for k in filter(pat.search, tensors) if shapes else ():
        p = pat.sub("", k)
        weight, cut = (key_map[p], None) if isinstance(key_map[p], str) else key_map[p][:2]
        want = cut[2] if cut and cut[0] == 1 else shapes.get(weight, (0, None))[1]
        if want and tensors[k].shape[1] != want:
            raise ValueError(f"trainwright: {p} takes {tensors[k].shape[1]} numbers in this LoRA and {want} in this model: a LoRA of another base")
    return found, own


class TrainwrightLoraInputs:
    """Applies one LoRA alone and records what reaches each layer while the workflow samples, for `tw.py merge --inputs`.
    harvestwright: trw-image-lora-inputs https://github.com/inclusionAI/Uni-merge tier - 2026-12-25"""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_name": (folder_paths.get_filename_list("loras"),),
            "save_as": ("STRING", {"default": "inputs-of-this-lora", "tooltip": "output/trainwright/<name>.safetensors; every run of the workflow adds to it (1 to 2 GB when full)"}),
            "positions": ("INT", {"default": 32, "min": 1, "max": 512, "tooltip": "tokens looked at per layer and step"}),
            "keep": ("INT", {"default": 1024, "min": 16, "max": 8192, "tooltip": "tokens per layer in the full file"}),
            "prompts": ("INT", {"default": 8, "min": 1, "max": 256, "tooltip": "how many different prompts you will run; each gets the same share of the file"})}}

    @classmethod
    def IS_CHANGED(cls, **_):
        return float("nan")                          # every run counts, also one with nothing changed

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "trainwright"
    DESCRIPTION = "Loads one LoRA at strength 1 and records the inputs of its layers. Run it with 8 or more prompts, then: tw.py merge."

    def patch(self, model, lora_name, save_as, positions, keep, prompts):
        import comfy.lora
        import comfy.patcher_extension as pe
        import comfy.sd
        import comfy.utils
        import safetensors
        import torch
        name = re.sub(r"[^\w.-]+", "-", save_as).strip(".-")
        if not name:
            raise ValueError("trainwright: save_as needs a name")
        path = os.path.join(folder_paths.get_output_directory(), "trainwright", name + ".safetensors")
        tensors = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_name), safe_load=True)
        shapes = {k: tuple(v.shape) for k, v in model.model.state_dict().items() if getattr(v, "ndim", 0) == 2}
        found, own = lora_layers(tensors, comfy.lora.model_lora_keys_unet(model.model, {}), shapes)
        patched, _ = comfy.sd.load_lora_for_models(model, None, tensors, 1.0, 0)

        def record(executor, *args, **kwargs):
            old = {}
            if os.path.exists(path):
                try:
                    with safetensors.safe_open(path, "pt") as f:            # copies: Windows cannot replace a file that is still mapped
                        old, meta = {k: f.get_tensor(k).clone() for k in f.keys()}, f.metadata()
                except safetensors.SafetensorError as e:
                    raise ValueError(f"trainwright: {path} is no whole safetensors file ({e}): delete it or choose another save_as")
                if (meta or {}).get("lora") != lora_name:
                    raise ValueError(f"trainwright: {path} holds the inputs of {(meta or {}).get('lora')}: choose another save_as")
            have = max((len(v) for v in old.values()), default=0)
            if have >= keep:
                print(f"trainwright: {path} is full ({have} tokens per layer); nothing recorded")
                return executor(*args, **kwargs)
            modules = dict(executor.class_obj.model_patcher.model.diffusion_model.named_modules())
            seen, handles = {}, []

            def hook(names):
                def f(module, inputs):
                    x = inputs[0].detach()
                    x = x.reshape(-1, x.shape[-1])
                    x = x[torch.linspace(0, len(x) - 1, min(positions, len(x))).long().to(x.device)].float()
                    for n, (_, start, count) in names:
                        y = x[:, start:start + count] if count else x
                        y = y / (y @ y.T).norm().clamp(min=1e-12).sqrt()          # every step and prompt weighs the same
                        seen.setdefault(n, []).append(y.half().cpu())
                return f
            at = {}
            for n, to in found.items():
                at.setdefault(to[0], []).append((n, to))
            try:
                for m, names in at.items():
                    if m in modules:
                        handles.append(modules[m].register_forward_pre_hook(hook(names)))
                result = executor(*args, **kwargs)
            finally:
                for h in handles:
                    h.remove()
            missed = sorted(own - set(seen))
            if missed:
                raise RuntimeError(f"trainwright: nothing reached {len(missed)} of this LoRA's layers, e.g. {missed[0]}")
            share = max(1, keep // prompts)                 # even over the steps and tokens of this run
            seen = {n: torch.cat(v) for n, v in seen.items()}
            seen = {n: v[torch.linspace(0, len(v) - 1, min(share, len(v))).long()] for n, v in seen.items()}
            new = {n: torch.cat(([old[n].half()] if n in old else []) + [v])[:keep].contiguous() for n, v in seen.items()}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            comfy.utils.save_torch_file(new, path + ".part", metadata={"lora": lora_name})
            os.replace(path + ".part", path)
            print(f"trainwright: {path}: {max(len(v) for v in new.values())} of {keep} tokens for each of {len(new)} layers")
            return result
        patched.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE, "trainwright_lora_inputs", record)
        return (patched,)


NODE_CLASS_MAPPINGS = {"TrainwrightJob": TrainwrightJob, "TrainwrightLoraInputs": TrainwrightLoraInputs}
NODE_DISPLAY_NAME_MAPPINGS = {"TrainwrightJob": "trainwright job (runs a training recipe)",
                              "TrainwrightLoraInputs": "trainwright: record what reaches a LoRA (for tw.py merge)"}
