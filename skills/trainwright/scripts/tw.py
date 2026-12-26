#!/usr/bin/env python3
# harvestwright: hsl-avoddiag https://github.com/humansensinglab/AVODDiag tier - 2026-12-01
# harvestwright: rd-moss-lora-shrink https://www.reddit.com/comments/1yhjkg3/ tier - 2026-12-12
"""trainwright: training runs as rerunnable recipe records (standard library only; shrink and merge need numpy).

Verbs: new, hash, check, config, run, record, rerun, diff, compare, slices, shrink, merge, leak.
Every verb prints JSON. Exit 0 ok, 2 a gate refused (reasons listed), 1 wrong use or unreadable input
(slices also exits 1 when a value is WEAK).
Private facts (trainer paths, disk floor, own bans, leak terms) come from TRAINWRIGHT_HOME.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

KINDS = ("image-lora", "video-lora", "voice", "llm")
PAGES = {"image-lora": "image", "video-lora": "video", "voice": "voice", "llm": "llm"}
TRAINERS = {
    "image-lora": ["ai-toolkit", "musubi-tuner", "kohya"],
    "video-lora": ["musubi-tuner", "ai-toolkit"],
    "voice": ["voxcpm"],
    "llm": ["unsloth", "trl"],
}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif", ".jxl"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".wmv", ".flv"}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus"}
WEIGHT_EXT = {".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".onnx", ".npz", ".npy"}
DATA_EXT = IMAGE_EXT | VIDEO_EXT | AUDIO_EXT | {".txt", ".caption", ".json", ".jsonl", ".csv", ".parquet"}
MEDIA_EXT = IMAGE_EXT | VIDEO_EXT | AUDIO_EXT | WEIGHT_EXT
MADE_BY_TRAINER = {"_controls", "_latent_cache", "_t_e_cache", "_clip_vision_cache"}  # folders ai-toolkit writes itself

# Licences. TERMS holds what each licence file or model card said on 2026-12-22 (references/licences.md).
OPEN = re.compile(r"(?i)\b(apache|mit|bsd|isc|cc0|own|public[- ]domain|unlicen[sc]e)\b|openrail|\bcc[- ]?by\b")
NONCOMMERCIAL = re.compile(r"(?i)\bnc\b|non-?commercial|\bresearch[- ](only|use|licen[sc]e)|\bpersonal[- ]use|\bacademic")
NO_DERIVATIVES = re.compile(r"(?i)\bnd\b|\bno-?deriv")
TERMS = (  # pattern for the base's name, path or licence; nc | conditions | countries; what it says
    (r"krea[ _-]?2", "conditions", "Krea 2 Community License: commercial use, outputs included, only under $1M yearly revenue; "
                                   "a shared model's name begins with 'Krea'"),
    (r"\bltx[ _-]?(video[ _-]?)?2", "conditions", "LTX-2.x Community License: free under $10M yearly revenue; "
                                                  "fine-tunes are passed on only under the same licence"),
    (r"ideogram[ _-]?4", "conditions", "Ideogram licence: commercial use only under $1M yearly revenue"),
    (r"flux[ ._-]?3|kommunity", "conditions", "FLUX Kommunity License: non-commercial, except outputs of users under $5M yearly revenue"),
    (r"minimax[ _-]?h3", "countries", "the MiniMax H3 licence does not cover the European Union, the United Kingdom, South Korea "
                                      "or the United States, outputs included"),
    (r"hunyuan[ _-]?video", "countries", "the HunyuanVideo licence does not cover the European Union, the United Kingdom or South Korea"),
    (r"qwen[ _-]?image[ _-]?2(?!\d)", "nc", "the Qwen Research License"),
    (r"flux[ ._-]?1[ _-]?dev|flux[ ._-]?2[ _-]?klein[ _-]?(base[ _-]?)?9b", "nc", "the FLUX Non-Commercial License"),
    (r"\banima\b|circlestone", "nc", "the CircleStone Non-Commercial License"),
)

IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
IP_OK = {"127.0.0.1", "0.0.0.0"}
HOME_DIR = re.compile(r"(?i)(?:\b[a-z]:[\\/]+|(?<![\w.~-])/(?:mnt/)?(?:[a-z]/)?)(?:users|home)[\\/]+([^\\/\s\"'`<>|:*?,;()\[\]{}]+)")
NOBODY = {"you", "user", "username", "name", "me", "yourname", "your-name", "someone", "runner", "runneradmin", "public",
          "default", "shared", "%username%", "$user", "..."}


class Bad(Exception):
    """Wrong use or unreadable input: printed as JSON, exit 1."""


def out(obj, code=0):
    print(json.dumps(obj, indent=1))
    sys.exit(code)


def home():
    h = os.environ.get("TRAINWRIGHT_HOME")
    return Path(h) if h else Path.home() / ".trainwright"


def load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise Bad(f"{p} is not valid JSON: {e}")


def save_text(p, text):
    with open(p, "w", encoding="utf-8", newline="\n") as f:  # Path.write_text takes no newline before Python 3.10
        f.write(text)


def save_json(p, obj):
    tmp = Path(str(p) + ".tmp")  # a crash while writing must not cost the recipe
    save_text(tmp, json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, p)


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def model_files(p):
    p = Path(p)
    return sorted(f for f in p.rglob("*") if f.is_file() and not any(x.startswith(".") for x in f.relative_to(p).parts)) if p.is_dir() else [p]


def model_hash(p):
    """sha256 of a model file, or of a folder's list of names and hashes."""
    p = Path(p)
    if not p.is_dir():
        return sha256(p)
    return hashlib.sha256("".join(f"{f.relative_to(p).as_posix()} {sha256(f)}\n" for f in model_files(p)).encode()).hexdigest()


def stamp(p):
    """Size and newest time: unchanged since hash --into means the 20 GB need no second hash at every check."""
    st = [f.stat() for f in model_files(p)]
    return [sum(s.st_size for s in st), max((s.st_mtime_ns for s in st), default=0)]


def hosts():
    p = home() / "hosts.json"
    return load_json(p) if p.exists() else {}


# ---------- new ----------
def skeleton(kind, name):
    return {
        "trainwright": 1,
        "name": name,
        "kind": kind,
        "use": "personal",  # personal | sellable | public-release
        "trainer": {"name": TRAINERS[kind][0], "version": ""},
        "base": {"name": "", "path": "", "arch": "", "sha256": "", "licence": "", "terms_ok": "", "gated": False},
        "dataset": {"root": "", "items": [], "captions": "", "subject": "",
                    "consent": "", "licence": ""},
        "config": {"rank": 16, "alpha": 16, "lr": 1e-4, "steps": 1000, "batch": 1,
                   "resolution": 1024, "save_every": 100, "seed": 42,
                   "quant": "auto", "low_vram": True, "trigger": ""},
        "eval": {"sheet": [], "strengths": [0.0, 0.6, 0.8, 1.0], "judge": "artwright-judge",
                 "scores": {}, "picked": ""},
        "runs": [],
        "output": {"dir": "", "files": []},
    }


def cmd_new(a):
    if a.kind not in KINDS:
        raise Bad(f"kind must be one of {', '.join(KINDS)}")
    p = Path(a.out or f"{a.name}.recipe.json")
    if p.exists() and not a.force:
        raise Bad(f"{p} exists; pick a new name or --force")
    r = skeleton(a.kind, a.name)
    if a.kind == "llm":
        r["config"].update({"lr": 2e-4, "steps": 500, "resolution": None, "quant": "4bit", "max_seq_len": 2048})
        r["eval"].update({"strengths": [], "judge": "lm-eval or held-out prompt sheet"})
    if a.kind == "voice":
        r["config"].update({"resolution": None, "batch": 2, "grad_accum": 8, "quant": ""})
        r["eval"].update({"strengths": [], "judge": "voicewright check + human listen"})
    if a.kind == "video-lora":
        r["config"].update({"resolution": 512, "frames": 33, "block_swap": 20})
    save_json(p, r)
    out({"ok": True, "recipe": str(p), "next": "write use, base.name, base.licence, base.arch and output.dir (<folder>/<name>); "
                                               "tw.py hash --into fills base and dataset; then tw.py check"})


# ---------- hash ----------
def dataset_files(root):
    """The files a trainer would read, and the rest. ai-toolkit walks every subfolder except hidden ones and its own."""
    take, rest = [], []
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        parts = f.relative_to(root).parts
        if not any(x.startswith(".") for x in parts) and not MADE_BY_TRAINER & set(parts[:-1]):
            (take if f.suffix.lower() in DATA_EXT else rest).append(f)
    return take, rest


def cmd_hash(a):
    p = Path(a.path)
    r = load_json(a.into) if a.into else {}
    if not a.manifest:
        o = {"ok": True, "file": str(p), "sha256": model_hash(p)}
        if a.into:
            r["base"].update({"path": str(p.resolve()), "sha256": o["sha256"], "stamp": stamp(p)})
            save_json(a.into, r)
            o["filled"] = "base.path, base.sha256"
        out(o)
    if not p.is_dir():
        raise Bad(f"{p} is not a folder")
    take, rest = dataset_files(p)
    if not take:
        raise Bad(f"no picture, video, sound or caption file in {p}")
    before = {i.get("file"): i.get("source", "") for i in r.get("dataset", {}).get("items", [])}
    items = []
    for f in take:
        name = f.relative_to(p).as_posix()
        items.append({"file": name, "sha256": sha256(f), "source": a.source or before.get(name, "")})
    o = {"ok": True, "root": str(p), "count": len(items), "left_out": [f.relative_to(p).as_posix() for f in rest]}
    if a.into:
        r["dataset"].update({"root": str(p.resolve()), "items": items})
        save_json(a.into, r)
        out(dict(o, filled="dataset.root, dataset.items", without_source=sum(not i["source"] for i in items)))
    out(dict(o, items=items))


# ---------- check ----------
def gpu_state():
    try:
        s = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        u, used, tot = [int(x.strip()) for x in s.stdout.strip().splitlines()[0].split(",")]
        return {"util": u, "used_mb": used, "total_mb": tot}
    except Exception:
        return None


def squash(s):
    return re.sub(r"[ ._-]", "", str(s)).lower()


def licence_gates(r):
    """A model carries the terms of its base and of its data. For anything that is sold or given away, a licence with
    conditions, or one this check does not know, stops the run until terms_ok says what was checked."""
    fail, warn = [], []
    use, base = r.get("use", "personal"), r.get("base", {})
    label = " ".join(str(base.get(k) or "") for k in ("name", "path", "licence"))
    known = [(kind, text) for rx, kind, text in TERMS if re.search(rx, label, re.I)]
    for what, o in (("base", base), ("dataset", r.get("dataset", {}))):
        lic, ok = str(o.get("licence") or "").strip(), str(o.get("terms_ok") or "").strip()
        text = lic.replace("_", "-")
        if re.match(r"(?i)licensed:\s*\S", text):  # a contract of your own
            continue
        if not lic:
            if what == "dataset" and use == "personal":
                warn.append("dataset.licence is empty: the run stays personal until it says what the data allows")
            elif what == "dataset":
                fail.append(f"dataset.licence is empty: a {use} model has to know what its data allows")
            continue
        mine = known if what == "base" else []
        kinds, terms = {k for k, _ in mine}, "; ".join(t for _, t in mine)
        nc = "nc" in kinds or (not mine and NONCOMMERCIAL.search(text))
        name = f"base is under {terms}, which" if "nc" in kinds else f"{what} licence '{lic}'"
        if "countries" in kinds:
            warn.append(terms)
        if use == "personal":
            continue
        if NO_DERIVATIVES.search(text):
            fail.append(f"{what} licence '{lic}' allows no derivatives: what is trained on it stays with you")
        elif nc and use == "sellable":
            fail.append(f"{name} is non-commercial: what is trained on it cannot be sold; a commercial licence you hold is written as "
                        f"{what}.licence 'licensed: <reference>'")
        elif nc:
            warn.append(f"{name} is non-commercial: give the model away free of charge and under the same licence")
        elif mine and not ok:
            fail.append(f"{terms}. Check each condition and write into base.terms_ok what you checked and when")
        elif not mine and not OPEN.search(text) and not ok:
            fail.append(f"{what} licence '{lic}' is not one this check knows: read it, then write into {what}.terms_ok what it allows and when you read it")
        elif re.search(r"(?i)\bsa\b|share-?alike", text):
            warn.append(f"{what} licence '{lic}' is share-alike: pass the model on under the same licence")
    plain = squash(label)
    for key, sink, say in (("banned_for_sale", fail, "never in something sold"),
                           ("avoid_bases", warn, "take another base unless a measured gain justifies it")):
        mine = hosts().get(key, [])
        hit = [b for b in ([mine] if isinstance(mine, str) else mine) if squash(b) and squash(b) in plain]
        if hit and (key != "banned_for_sale" or use == "sellable"):
            sink.append(f"the base is on your {key} list in hosts.json ({hit[0]}): {say}")
    return fail, warn


def consent_ok(s):
    s = str(s or "").strip()
    m = re.match(r"granted:(\d{4}-\d{2}-\d{2})\s+\S", s)
    if m:
        try:
            return dt.date.fromisoformat(m[1]) <= dt.date.today()
        except ValueError:
            return False
    return s in ("self", "public-domain", "synthetic") or bool(re.match(r"licensed:\s*\S", s))


def some(names):
    return f"{names[:3]}{' ...' if len(names) > 3 else ''}"


def hub_id(path):
    """org/repo or org/repo/file, as a trainer downloads it: no path on this machine."""
    return (bool(re.fullmatch(r"[\w.-]+/[\w.-]+(/[\w./-]+)?", path)) and not Path(path).exists()
            and not (path.count("/") == 1 and Path(path).suffix.lower() in WEIGHT_EXT))


def gates(r, recipe_path, deep=True):
    fail, warn = [], []
    base, ds, c = r.get("base", {}), r.get("dataset", {}), r.get("config", {})
    kind, trainer = r.get("kind"), r.get("trainer", {}).get("name")
    picture = kind in ("image-lora", "video-lora")
    for k in ("name", "path", "licence"):
        if not base.get(k):
            fail.append(f"base.{k} is empty")
    path = str(base.get("path") or "")
    if not base.get("sha256") and not (hub_id(path) and base.get("revision")):
        fail.append("base.sha256 is empty (tw.py hash <file or folder> --into <recipe>; for a Hugging Face id write the commit into base.revision)")
    for sink, more in zip((fail, warn), licence_gates(r)):
        sink += more
    if base.get("gated"):
        warn.append("gated base: whoever repeats this run needs an account there and has to accept its terms first")
    if trainer == "ai-toolkit" and picture and not base.get("arch"):
        warn.append("base.arch is empty: ai-toolkit then loads the base as SD 1.5; write zimage, flux2_klein_4b, sdxl ... (references/image.md)")
    elif trainer == "ai-toolkit" and picture and aitk_arch(r).split(":")[0] not in {k.split(":")[0] for k in AITK}:
        near = next((k for k in AITK if squash(k) == squash(base["arch"])), "")
        warn.append(f"base.arch '{base['arch']}' is no model name of ai-toolkit {AITK_VERSION}, which stops on a name it does not know"
                    + (f": write {near}" if near else ""))
    # dataset
    items = ds.get("items", [])
    if not items:
        fail.append("dataset.items is empty (tw.py hash <folder> --manifest --source \"<where from>\" --into <recipe> fills it)")
    if ds.get("subject") and not consent_ok(ds.get("consent")):
        fail.append(f"dataset subject '{ds['subject']}' has no consent record "
                    "(self | granted:YYYY-MM-DD <who> | public-domain | licensed:<terms> | synthetic)")
    if kind == "voice" and not ds.get("subject"):
        fail.append("voice dataset needs dataset.subject (whose voice) and consent")
    unsourced = [it.get("file") for it in items if not it.get("source")]
    if unsourced:
        fail.append(f"{len(unsourced)} dataset files have no source: {some(unsourced)}")
    if deep and path and not hub_id(path):
        if not Path(path).exists():
            fail.append(f"base file not found: {path}")
        elif base.get("sha256") and base.get("stamp") != stamp(path) and model_hash(path) != base["sha256"]:
            fail.append("the base file changed since its hash was recorded: this is not the model the recipe names")
    if deep and ds.get("root"):
        root = Path(ds["root"])
        there = {it["file"]: root / it["file"] for it in items}
        missing = [n for n, p in there.items() if not p.exists()]
        bad = [it["file"] for it in items if it.get("sha256") and it["file"] not in missing and sha256(there[it["file"]]) != it["sha256"]]
        found = [p.relative_to(root).as_posix() for p in dataset_files(root)[0]] if items and root.is_dir() else []
        for n, say in ((bad, "changed since the manifest"), (missing, "are missing"),
                       ([n for n in found if n not in there], "are in the folder but not in the manifest, and the trainer would read them")):
            if n:
                fail.append(f"{len(n)} dataset files {say}: {some(n)}")
    # config
    if "seed" not in c:
        fail.append("config.seed missing: a run without a seed cannot be repeated")
    if trainer == "voxcpm" and c.get("seed", 42) != 42:
        warn.append(f"VoxCPM always seeds with 42 and reads no other seed: config.seed {c['seed']} is not what will be used")
    if picture and c.get("save_every", 0) > 250:
        warn.append("save_every > 250: style LoRAs often peak early; save every 100 and pick by eye")
    if picture and 0.0 not in r.get("eval", {}).get("strengths", []):
        fail.append("eval.strengths lacks 0.0: every strength sweep needs a strength-0 control")
    # output: the folder the trainer really writes to has to be new
    od, name = r.get("output", {}).get("dir"), str(r.get("name", ""))
    if not od:
        fail.append("output.dir is empty: write <folder>/<name>. Without it the trainer uses its own default folder, where an older run of this name would be resumed")
    elif trainer == "ai-toolkit" and Path(od).name != name:
        fail.append(f"output.dir ends in '{Path(od).name}' but the run is named '{name}', and ai-toolkit writes to {Path(od).parent / name}: make them match")
    elif Path(od).exists() and any(Path(od).iterdir()):
        fail.append(f"output.dir {od} is not empty: ai-toolkit and VoxCPM resume a run of the same name, other trainers overwrite its files; "
                    "use a new name (tw.py rerun)")
    # host
    if deep:
        g = gpu_state()
        if g and (g["util"] > 10 or g["used_mb"] > 6000):
            warn.append(f"GPU busy ({g['util']}% load, {g['used_mb']} MB): queue behind it, never stop the other job")
        floor = float(hosts().get("disk_floor_gb", 20))
        probe = (Path(od) if od else Path(recipe_path)).resolve()
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free = shutil.disk_usage(probe).free / 1e9
            if free < floor:
                fail.append(f"{probe} has {free:.0f} GB free, under the {floor:.0f} GB floor (disk_floor_gb in {home() / 'hosts.json'})")
        except OSError:
            pass
    return fail, warn


def cmd_check(a):
    fail, warn = gates(load_json(a.recipe), a.recipe, deep=not a.shallow)
    out({"ok": not fail, "fail": fail, "warn": warn}, 2 if fail else 0)


# ---------- config ----------
def yaml_scalar(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        s = repr(v)
        return s.replace("e", ".0e") if "e" in s and "." not in s else s  # plain YAML reads 5e-05 as text
    return json.dumps(str(v))


def to_yaml(obj, ind=0):
    sp = "  " * ind
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{sp}{k}:")
                lines.append(to_yaml(v, ind + 1))
            else:
                lines.append(f"{sp}{k}: {yaml_scalar(v) if not isinstance(v, (dict, list)) else ('{}' if isinstance(v, dict) else '[]')}")
    else:
        for v in obj:
            if isinstance(v, dict):
                first = True
                for line in to_yaml(v, ind + 1).splitlines():
                    lines.append((f"{sp}- " + line.strip()) if first else line)
                    first = False
            else:
                lines.append(f"{sp}- {yaml_scalar(v)}")
    return "\n".join(lines)


# ai-toolkit's own default for every model it lists: transformer quant, text encoder quant, timestep type (None: ddpm).
# Source: extensions_built_in/diffusion_models/ui.tsx, version 0.14.4 of 2026-12-21, read 2026-12-22.
AITK_VERSION = "0.14.4"
AITK = {arch: d for archs, d in (
    ("sd1 sdxl", ("", "", None)),
    ("anima", ("", "", "weighted")),
    ("wan21:1b lumina2 omnigen2", ("", "qfloat8", "sigmoid")),
    ("zimage flux2 flux2_klein_4b flux2_klein_9b qwen_image qwen_image_edit qwen_image_edit_plus flux_kontext ernie_image "
     "hidream_e1 wan21_i2v wan22_5b ltx2 ltx2.3", ("qfloat8", "qfloat8", "weighted")),
    ("krea2 ideogram4 wan22_14b wan22_14b_i2v nucleus_image zimage_l2p prx_pixel mageflow mageflow_edit boogu_image boogu_image_edit",
     ("qfloat8", "qfloat8", "linear")),
    ("flux flex1 chroma zeta_chroma wan21", ("qfloat8", "qfloat8", "sigmoid")),
    ("hidream", ("qfloat8", "qfloat8", "shift")),
    ("hidream_o1", ("qfloat8", "", "weighted")),
    ("ostris_mgit", ("float8", "", "sigmoid")),
    ("qwen_image_2 flux3 moss_image ming_image p_h3_image iris3b", ("convrot8", "convrot8", "shift")),
    ("ideogram4.6", ("convrot8", "convrot8", "linear")),
    ("ltx2.5 fibo2", ("convrot8", "convrot8", "weighted")),
    ("sensenova_u16", ("convrot8", "convrot8", "sigmoid")),
    ("minimax_h3 minimax_h3_ref2va minimax_h3_image minimax_h3_omni minimax_h3_vsa", ("convrot8", "nvfp4", "shift")),
) for arch in archs.split()}
QTYPE = re.compile(r"(qfloat8\w*|float8\w*|qint[248]|int8|uint[2-8]|convrot\w+|nvfp4|orbit\w+)(\|.+)?")


def aitk_arch(r):
    a = r["base"].get("arch") or ""
    return "sd1" if a in ("sd15", "sd1.5") else a  # the trainer knows SD 1.5 only as sd1


def settle(r):
    """The settings the recipe leaves open ('auto' or missing), filled with the trainer's default for this model."""
    c = r["config"]
    arch = aitk_arch(r) or "sd1"
    quant, quant_te, step = AITK.get(arch) or AITK.get(arch.split(":")[0]) or ("qfloat8", "qfloat8", "sigmoid")
    if not c.get("quant", "auto"):
        quant_te = ""
    pick = {"quant": quant, "quant_te": quant_te, "noise_scheduler": "flowmatch" if step else "ddpm"}
    if c.get("noise_scheduler", pick["noise_scheduler"]) == "flowmatch":
        pick["timestep_type"] = step or "sigmoid"
    return {k: v for k, v in pick.items() if c.get(k, "auto") == "auto"}


def full(p):
    """Absolute, because the trainer runs in its own folder; a Hugging Face id stays as it is."""
    return Path(p).resolve().as_posix() if Path(p).exists() else p


def merge(d, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            merge(d[k], v)
        elif isinstance(v, dict) and k == "datasets":
            merge(d[k][0], v)
        else:
            d[k] = v


def aitoolkit_config(r):
    """Keys as jobs/process/BaseTrainProcess.py and toolkit/config_modules.py read them."""
    c, b, d = dict(r["config"], **settle(r)), r["base"], r["dataset"]
    empty = [n for n, v in (("base.path", b.get("path")), ("dataset.root", d.get("root")), ("output.dir", r["output"].get("dir"))) if not v]
    if empty:
        raise Bad(f"{', '.join(empty)} empty: run tw.py check first")
    for k in ("quant", "quant_te"):
        if c[k] and not QTYPE.fullmatch(c[k]):
            raise Bad(f"config.{k} '{c[k]}' is no quant type of ai-toolkit: use auto, '' (none), qfloat8, float8, convrot8, convrot4, nvfp4 or uint2 to uint8")
    side, flow, turbo = c.get("resolution") or 512, c["noise_scheduler"] == "flowmatch", aitk_arch(r).endswith(":turbo")
    proc = {
        "type": "sd_trainer",
        "training_folder": Path(r["output"]["dir"]).resolve().parent.as_posix(),
        "training_seed": c["seed"],
        "device": "cuda:0",
        "trigger_word": c.get("trigger") or None,
        "network": {"type": "lora", "linear": c["rank"], "linear_alpha": c.get("alpha", c["rank"])},
        "save": {"dtype": "float16", "save_every": c["save_every"], "max_step_saves_to_keep": 50},
        "datasets": [{"folder_path": full(d["root"]), "caption_ext": "txt", "caption_dropout_rate": 0.05, "resolution": [side]}],
        "train": {"batch_size": c["batch"], "steps": c["steps"], "gradient_accumulation": c.get("grad_accum", 1),
                  "train_unet": True, "train_text_encoder": False, "gradient_checkpointing": True,
                  "noise_scheduler": c["noise_scheduler"], "optimizer": "adamw8bit", "lr": c["lr"],
                  "dtype": "bf16", "disable_sampling": bool(c.get("disable_sampling"))},
        "model": {"name_or_path": full(b["path"]), "quantize": bool(c["quant"]), "qtype": c["quant"] or "qfloat8",
                  "quantize_te": bool(c["quant_te"]), "qtype_te": c["quant_te"] or "qfloat8", "low_vram": bool(c.get("low_vram"))},
        "sample": {"sampler": c["noise_scheduler"], "sample_every": c["save_every"], "width": side, "height": side,
                   "seed": c["seed"], "walk_seed": False, "sample_steps": c.get("sample_steps", 9 if turbo else 25),
                   "guidance_scale": c.get("guidance", 1.0 if turbo else 4.0 if flow else 6.0),
                   "prompts": [p if isinstance(p, str) else p.get("prompt", "") for p in r["eval"].get("sheet", [])][:6] or ["a photo"]},
    }
    if aitk_arch(r):
        proc["model"]["arch"] = aitk_arch(r)
    if flow:
        proc["train"]["timestep_type"] = c["timestep_type"]
    if r["kind"] == "video-lora":
        proc["datasets"][0]["num_frames"] = proc["sample"]["num_frames"] = c.get("frames", 33)
    merge(proc, c.get("extra") or {})
    return {"job": "extension", "config": {"name": r["name"], "process": [proc]},
            "meta": {"name": r["name"], "version": "1.0", "trainwright_recipe": True}}


def cmd_config(a):
    r = load_json(a.recipe)
    t = a.trainer or r["trainer"]["name"]
    stem = re.sub(r"(\.recipe)?\.json$", "", Path(a.recipe).name)
    outp = Path(a.out) if a.out else Path(a.recipe).parent / f"{stem}.{t}{'.yaml' if t == 'ai-toolkit' else '.json'}"
    if outp.resolve() == Path(a.recipe).resolve():
        raise Bad("config output would overwrite the recipe; pass --out")
    if t == "ai-toolkit":
        text, chosen = to_yaml(aitoolkit_config(r)) + "\n", settle(r)
        save_text(outp, text)
        if chosen:  # the recipe is the record, so it keeps what was chosen
            r["config"].update(chosen)
            save_json(a.recipe, r)
        out({"ok": True, "trainer": t, "config": str(outp), "proven_on_real_trainer": True, "chosen": chosen})
    save_json(outp, {"trainer": t, "base": r["base"]["path"], "dataset": r["dataset"]["root"], **r["config"]})
    out({"ok": True, "trainer": t, "config": str(outp), "proven_on_real_trainer": False,
         "note": f"a list of settings, not a file {t} reads: map them with references/{PAGES.get(r['kind'], 'image')}.md, smoke-test a few steps, "
                 "start it with tw.py run <recipe> -- <command>"})


# ---------- run ----------
def trainer_cmd(r, cfg):
    t = r["trainer"]["name"]
    if t != "ai-toolkit":
        return [], f"'{t}' does not read this file: give its own command, tw.py run <recipe> -- <command ...> (references/{PAGES.get(r.get('kind'), 'image')}.md)"
    ent = hosts().get("trainers", {}).get(t)
    if not ent:
        return [], f"no install for trainer '{t}' in {home() / 'hosts.json'} (trainers.{t}.python and .entry)"
    return [ent["python"], ent["entry"], str(Path(cfg).resolve())], None if Path(cfg).exists() else f"no such file: {cfg} (tw.py config writes it)"


def commit_of(cmd):
    """Commit of the repository the trainer script lives in, '' when there is none."""
    script = next((Path(x) for x in cmd if x.endswith(".py") and Path(x).is_file()), None)
    try:
        p = subprocess.run(["git", "-C", str(script.resolve().parent), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15) if script else None
        return p.stdout.strip() if p and p.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def cmd_run(a):
    if a.steps is not None:
        raise Bad("run takes the steps from the trainer's config. A smoke run is a copy: tw.py rerun <recipe> <name>-smoke --steps N, then config and run that")
    r = load_json(a.recipe)
    fail, warn = gates(r, a.recipe, deep=True)
    cmd, cwd, entry = a.command, None, {}
    if not cmd:
        if not a.config:
            raise Bad("give the config tw.py config wrote, or a command after --")
        cmd, err = trainer_cmd(r, a.config)
        if err:
            fail.append(err)
        else:
            cwd, entry = Path(cmd[1]).parent, {"config_sha256": sha256(a.config)}
            if Path(a.config).read_text(encoding="utf-8") != to_yaml(aitoolkit_config(r)) + "\n":
                warn.append("the config differs from what tw.py config writes for this recipe, so the recipe does not record this run: "
                            "put hand edits into config.extra and write it again")
    version, was = commit_of(cmd), r["trainer"].get("version", "")
    if version and was and version != was:
        warn.append(f"the trainer is at commit {version[:9]}, the recipe was last run at {was[:9]}: results can differ")
    if fail or a.dry:
        out(dict({"ok": not fail, "fail": fail, "warn": warn}, **({"dry": True, "would_run": cmd} if a.dry else {})), 2 if fail else 0)
    log = Path(a.recipe).with_suffix(".log")
    entry.update({"started": now(), "cmd": cmd, "steps": r["config"].get("steps"), "log": str(log)})
    r["trainer"]["version"] = version or was
    r.setdefault("runs", []).append(entry)
    save_json(a.recipe, r)  # before the start: a run that never comes back is still in the record
    code = None
    try:
        with open(log, "wb") as lf:
            code = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=cwd,
                                  env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")).returncode
    except OSError as e:
        entry["error"] = str(e)
    finally:
        entry.update({"ended": now(), "exit": code})
        r = load_json(a.recipe)  # it may have been edited while the training ran
        r["runs"] = [x for x in r.get("runs", []) if x.get("started") != entry["started"]] + [entry]
        save_json(a.recipe, r)
    out({"ok": code == 0, "run": entry, "warn": warn}, 0 if code == 0 else 2)


# ---------- record ----------
def cmd_record(a):
    r = load_json(a.recipe)
    scores = {}
    for s in a.score or []:
        k, eq, v = s.partition("=")
        if not eq or not k:
            raise Bad(f"--score needs name=value, got '{s}'")
        try:
            scores[k] = float(v)
        except ValueError:
            scores[k] = v
        if isinstance(scores[k], float) and not math.isfinite(scores[k]):
            raise Bad(f"{s} is not a score: the run diverged or the evaluation broke")
    if a.files:
        r["output"]["files"] = [{"file": f, "sha256": sha256(f)} for f in a.files]
    r["eval"]["scores"].update(scores)
    if a.pick:
        r["eval"]["picked"] = a.pick
    if a.vocab:
        r["eval"]["vocab"] = a.vocab
    save_json(a.recipe, r)
    missing = [k for k in ("picked", "scores") if not r["eval"].get(k)]
    warn = []
    v = r["eval"].get("vocab")
    for k in ("eval_loss", "loss"):
        loss = r["eval"]["scores"].get(k)
        if v and isinstance(loss, float):
            chance = math.log(int(v))
            if loss >= 0.9 * chance:
                warn.append(f"LOSS-AT-CHANCE: {k} {loss} >= 0.9 x ln({v}) = {0.9 * chance:.2f}; "
                            "nothing learned, or labels or template broken")
            break
    out({"ok": True, "recipe": a.recipe, "still_missing": missing, "warn": warn})


# ---------- rerun ----------
def cmd_rerun(a):
    r = load_json(a.recipe)
    n = json.loads(json.dumps(r))
    n.update({"name": a.name, "runs": [], "rerun_of": {"name": r["name"], "recipe": str(a.recipe)}})
    n["eval"].update({"scores": {}, "picked": ""})
    od = r["output"].get("dir")
    n["output"] = {"dir": str(Path(od).parent / a.name) if od else "", "files": []}
    note = "same seed, config and dataset hashes; compare with tw.py diff after the run"
    if a.steps is not None:
        if a.steps < 1:
            raise Bad("--steps needs a positive number")
        n["config"]["steps"] = a.steps
        note = f"a copy that trains {a.steps} steps: tw.py config and tw.py run it to prove the setup"
    p = Path(a.recipe).parent / f"{a.name}.recipe.json"
    if p.exists() or a.name == r["name"]:
        raise Bad(f"{p} exists: a run name is used once")
    save_json(p, n)
    fail, warn = gates(n, p, deep=True)
    out({"ok": not fail, "recipe": str(p), "fail": fail, "warn": warn, "note": note}, 2 if fail else 0)


# ---------- diff ----------
def flat(o, pre=""):
    if isinstance(o, dict):
        d = {}
        for k, v in o.items():
            d.update(flat(v, f"{pre}{k}."))
        return d
    return {pre.rstrip("."): o}


EVAL_SETUP = ("eval.window", "eval.stride", "eval.tokens_hash", "eval.tokenizer", "eval.decode")


def run_weights(r):
    """The LoRA a run ended with: the recorded output file, else the last one the trainer wrote under the run's name."""
    kept = [f["file"] for f in r["output"].get("files") or [] if str(f.get("file", "")).endswith(".safetensors")]
    p = Path(kept[0]) if kept else Path(r["output"].get("dir") or ".") / f"{r['name']}.safetensors"
    if not p.is_file():
        raise Bad(f"no LoRA of run '{r['name']}' to compare: {p} is missing")
    return p


def alike(pa, pb):
    """Cosine between the updates two LoRAs add to the model, and the layer where they differ most. A cosine over all stored
    numbers counts the alpha values too: they are the same in every run and so large that two unrelated runs score 0.96."""
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        raise Bad("diff --weights needs numpy (pip install numpy)")
    ma, mb = ({pre: factors(t, dk, uk, ak)[:2] for pre, dk, uk, ak in lora_modules(t)} for t in (st_read(pa)[0], st_read(pb)[0]))
    both = sorted(set(ma) & set(mb))

    def dot(x, y):  # sum of all products of (up @ down) entries, without building the full matrices
        return float(((x[0].T @ y[0]) * (x[1] @ y[1].T)).sum())
    try:
        rows = [(k, dot(ma[k], mb[k]), dot(ma[k], ma[k]), dot(mb[k], mb[k])) for k in both]
    except ValueError:
        rows = []
    ab, aa, bb = (sum(r[i] for r in rows) for i in (1, 2, 3))
    if not aa or not bb:
        raise Bad(f"{pa.name} and {pb.name} have no trained layer of the same shape in common: LoRAs of different bases")
    low = min((r for r in rows if r[2] and r[3]), key=lambda r: r[1] / math.sqrt(r[2] * r[3]))
    return {"a": str(pa), "b": str(pb), "layers": len(both), "only_in_one": len(set(ma) ^ set(mb)),
            "cosine": round(ab / math.sqrt(aa * bb), 6), "size_b_over_a": round(math.sqrt(bb / aa), 4),
            "furthest_layer": [low[0], round(low[1] / math.sqrt(low[2] * low[3]), 6)]}


def cmd_diff(a):
    ra, rb = load_json(a.a), load_json(a.b)
    x, y = flat(ra), flat(rb)
    sx, sy = ra["eval"].get("scores", {}), rb["eval"].get("scores", {})
    mm = {k: [x.get(k), y.get(k)] for k in EVAL_SETUP if x.get(k) != y.get(k)}
    if mm and (sx or sy):
        out({"ok": False, "fail": ["EVAL-MISMATCH: scores were measured on a different eval setup; "
                                   "rerun both with the same tokens, window, stride and tokenizer"],
             "eval_setup_differences": mm}, 2)
    fa, fb = ({i["file"]: i.get("sha256") for i in r["dataset"].get("items", [])} for r in (ra, rb))
    files = {"added": sorted(set(fb) - set(fa)), "removed": sorted(set(fa) - set(fb)), "changed": sorted(f for f in fa if f in fb and fa[f] != fb[f])}
    skip = re.compile(r"^(name|runs|output|rerun_of|dataset\.items|base\.stamp|eval\.scores|eval\.picked|eval\.slices)")
    d = {k: [x.get(k), y.get(k)] for k in sorted(set(x) | set(y)) if not skip.match(k) and x.get(k) != y.get(k)}
    same = not d and not any(files.values())
    res = {"ok": True, "same_recipe": same, "recipe_differences": d, "dataset_changes": files,
           "scores": {k: [sx.get(k), sy.get(k)] for k in sorted(set(sx) | set(sy))}}
    if a.weights:
        res["weights"] = alike(run_weights(ra), run_weights(rb))
        if same and res["weights"]["cosine"] < 0.5:
            res["warn"] = ["the recipes agree and the weights do not: another trainer commit, a config edited by hand, or a seed the trainer never read"]
    out(res)


# ---------- compare ----------
TRUE = {"true", "yes", "y", "pass", "passed", "right", "correct", "1", "1.0"}
FALSE = {"false", "no", "n", "fail", "failed", "wrong", "incorrect", "0", "0.0"}


def truth(v, where):
    """JSON true/false, 1/0 or a plain word; bool('false') would count as right."""
    s = str(v).strip().lower()
    if s not in TRUE | FALSE:
        raise Bad(f"{where}: {v!r} is neither true nor false")
    return s in TRUE


def json_rows(p):
    for n, line in enumerate(Path(p).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            where = f"{Path(p).name} line {n}"
            try:
                o = json.loads(line)
            except json.JSONDecodeError as e:
                raise Bad(f"{where} is not valid JSON: {e}")
            if not isinstance(o, dict):
                raise Bad(f"{where} is not a JSON object")
            yield n, where, o


def is_nan(v):
    return isinstance(v, float) and math.isnan(v)


def load_items(p):
    items, nan = {}, 0
    for n, where, o in json_rows(p):
        if "correct" not in o:
            raise Bad(f"{where} has no 'correct'")
        nan += any(is_nan(v) for v in o.values())
        key = str(o.get("id", n))
        if key in items:
            raise Bad(f"{where}: id {key} appears more than once; the paired test needs one answer per item")
        items[key] = truth(o["correct"], where)
    return items, nan


def mcnemar_p(b, c):
    """Exact two-sided McNemar: binomial(b + c, 0.5) on the disagreements."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def cmd_compare(a):
    xa, na = load_items(a.a)
    xb, nb = load_items(a.b)
    if na or nb:
        out({"ok": False, "fail": [f"EVAL-NAN: NaN values in results ({na} in a, {nb} in b); "
                                   "score with log_softmax, not a hand-written softmax"]}, 2)
    ids = sorted(set(xa) & set(xb))
    if not ids:
        out({"ok": False, "fail": ["no shared item ids"]}, 2)
    b = sum(xa[i] and not xb[i] for i in ids)
    c = sum(xb[i] and not xa[i] for i in ids)
    pv = mcnemar_p(b, c)
    thr = 0.05 / max(1, a.pairs)
    warn = [] if len(ids) >= 200 else [f"only {len(ids)} items: any ranking is indicative; a blind human pass decides"]
    if set(xa) != set(xb):
        warn.append(f"{len(set(xa) ^ set(xb))} items in only one file were left out")
    out({"ok": True, "items": len(ids), "acc_a": round(sum(xa[i] for i in ids) / len(ids), 4),
         "acc_b": round(sum(xb[i] for i in ids) / len(ids), 4), "only_a_right": b, "only_b_right": c,
         "p": round(pv, 6), "threshold": thr,
         "verdict": ("a better" if b > c else "b better") if pv < thr else "not distinguishable", "warn": warn})


# ---------- slices ----------
# harvestwright: hsl-avoddiag https://github.com/humansensinglab/AVODDiag tier - 2026-12-01
def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def cmd_slices(a):
    rows = []
    for _, where, o in json_rows(a.results):
        if "pass" in o:
            ok = truth(o["pass"], where)
        elif "score" in o:
            if is_nan(o["score"]) or not isinstance(o["score"], (int, float)):
                out({"ok": False, "fail": [f"{where}: score is {o['score']}, not a number; a NaN is a broken judge, not a failed item"]}, 2)
            ok = o["score"] >= a.threshold
        else:
            out({"ok": False, "fail": [f"{where}: each row needs pass or score"]}, 2)
        rows.append((o.get("attrs") or {}, ok))
    if not rows:
        out({"ok": False, "fail": ["no rows"]}, 2)
    overall = sum(ok for _, ok in rows) / len(rows)
    groups = {}
    for attrs, ok in rows:
        for k, v in attrs.items():
            groups.setdefault(f"{k}={v}", []).append(ok)
    slices, weak = {}, []
    for key in sorted(groups):
        g = groups[key]
        lo, hi = wilson(sum(g), len(g), a.z)
        s = {"n": len(g), "rate": round(sum(g) / len(g), 4), "ci": [round(lo, 4), round(hi, 4)]}
        if len(g) < a.min_n:
            s["flag"] = "too few"
        elif hi < overall:
            s["flag"] = "WEAK"
            weak.append(key)
        slices[key] = s
    res = {"items": len(rows), "overall": round(overall, 4), "z": a.z, "slices": slices, "weak": weak}
    if a.save_to:
        r = load_json(a.save_to)
        r.setdefault("eval", {})["slices"] = res
        save_json(a.save_to, r)
    out(dict({"ok": not weak}, **res), 1 if weak else 0)


# ---------- shrink (SVD rank reduction of a trained LoRA; needs numpy) ----------
# harvestwright: rd-moss-lora-shrink https://www.reddit.com/comments/1yhjkg3/ tier - 2026-12-12
ST_DT = {"F32": ("<f4", 4), "F16": ("<f2", 2), "BF16": ("<u2", 2), "F64": ("<f8", 8),
         "I64": ("<i8", 8), "I32": ("<i4", 4), "I16": ("<i2", 2), "I8": ("i1", 1), "U8": ("u1", 1), "BOOL": ("u1", 1)}
LORA_PAIRS = ((".lora_down.weight", ".lora_up.weight"), (".lora_A.weight", ".lora_B.weight"),
              (".lora.down.weight", ".lora.up.weight"))


def st_read(path):
    """Read a safetensors file into {name: numpy array} (BF16 widened to float32) and its metadata."""
    import numpy as np
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[:8], "little")
    head = json.loads(raw[8:8 + n])
    meta = head.pop("__metadata__", {}) or {}
    base, tensors = 8 + n, {}
    for k, v in head.items():
        dt, _ = ST_DT[v["dtype"]]
        s, e = v["data_offsets"]
        arr = np.frombuffer(raw[base + s:base + e], dtype=dt).reshape(v["shape"])
        if v["dtype"] == "BF16":
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        tensors[k] = arr
    return tensors, meta


def st_write(path, tensors, meta=None, dtype="bf16"):
    """Write {name: array}; float tensors are cast to dtype (fp32, fp16, bf16 with round-to-nearest-even)."""
    import numpy as np
    head, blobs, off = {}, [], 0
    for k in sorted(tensors):
        a = np.ascontiguousarray(tensors[k]).reshape(np.shape(tensors[k]))
        if a.dtype.kind == "f":
            a32 = a.astype(np.float32)
            if dtype == "bf16":
                u = a32.view(np.uint32)
                b = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")
                code = "BF16"
            elif dtype == "fp16":
                b, code = a32.astype("<f2"), "F16"
            else:
                b, code = a32.astype("<f4"), "F32"
        else:
            code = {"i8": "I64", "i4": "I32", "i2": "I16", "i1": "I8", "u1": "U8"}[a.dtype.str[1:]]
            b = a
        data = b.tobytes()
        head[k] = {"dtype": code, "shape": list(a.shape), "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    if meta:
        head["__metadata__"] = {str(k): str(v) for k, v in meta.items()}
    hj = json.dumps(head, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(len(hj).to_bytes(8, "little"))
        f.write(hj)
        for d in blobs:
            f.write(d)


def lora_modules(t):
    """Yield (prefix, down_key, up_key, alpha_key or None) for every LoRA pair in a state dict."""
    for k in sorted(t):
        for dn, up in LORA_PAIRS:
            if k.endswith(dn):
                pre = k[:-len(dn)]
                if pre + up in t:
                    ak = pre + ".alpha"
                    yield pre, k, pre + up, (ak if ak in t else None)


def factors(t, dk, uk, ak):
    """The update as two thin matrices, up (out x r, times alpha/r) and down (r x in); conv kernels flattened."""
    import numpy as np
    down, up = t[dk].astype(np.float64), t[uk].astype(np.float64)
    r = down.shape[0]
    alpha = float(np.asarray(t[ak]).reshape(-1)[0]) if ak else float(r)
    return up.reshape(up.shape[0], -1) * (alpha / r), down.reshape(r, -1), r


def thin_svd(up, down):
    """SVD of up @ down from its thin factors: the same numbers as from the full matrix, in milliseconds instead of a minute."""
    import numpy as np
    qu, ru = np.linalg.qr(up)
    qd, rd = np.linalg.qr(down.T)
    u, s, vt = np.linalg.svd(ru @ rd.T, full_matrices=False)
    return qu @ u, s, vt @ qd.T


def gap2(a, b):
    """Squared Frobenius distance of two updates given as (up, down)."""
    import numpy as np
    ru = np.linalg.qr(np.hstack([a[0], -b[0]]), mode="r")
    rd = np.linalg.qr(np.vstack([a[1], b[1]]).T, mode="r")
    return float(((ru @ rd.T) ** 2).sum())


def peft_scale(src, warn):
    """(alpha as a function of the new rank) from the adapter_config.json beside a PEFT file, or None."""
    p = src.parent / "adapter_config.json"
    if not p.exists():
        return None
    c = load_json(p)
    r, alpha, rs = c.get("r"), c.get("lora_alpha"), bool(c.get("use_rslora"))
    if not r or not alpha:
        return None
    if c.get("rank_pattern") or c.get("alpha_pattern"):
        warn.append("adapter_config.json sets ranks per layer (rank_pattern, alpha_pattern): change those by hand")

    def alpha_for(k):
        a = alpha * ((k / r) ** 0.5 if rs else k / r)
        return int(a) if float(a).is_integer() else a
    return alpha_for


def cmd_shrink(a):
    try:
        import numpy as np
    except ImportError:
        raise Bad("shrink needs numpy (pip install numpy)")
    src = Path(a.lora)
    try:
        t, meta = st_read(src)
    except (OSError, ValueError, KeyError) as e:
        raise Bad(f"not a readable safetensors file: {src} ({type(e).__name__})")
    mods = list(lora_modules(t))
    if not mods:
        raise Bad("no LoRA pairs found (lora_down/lora_up, lora_A/lora_B)")
    mid = [k for k in t if k.endswith(".lora_mid.weight")]
    if mid:
        raise Bad(f"{len(mid)} layers have a third matrix (lora_mid, a Tucker LoCon): cutting only up and down would break them")
    try:
        ranks = sorted({int(x) for x in a.rank.split(",") if x.strip()})
    except ValueError:
        ranks = []
    if not ranks or ranks[0] < 1:
        raise Bad(f"--rank needs positive integers, e.g. 1,4,16; got '{a.rank}'")
    outdir = Path(a.out) if a.out else src.parent
    outdir.mkdir(parents=True, exist_ok=True)
    warn = []
    dora = sum(k.endswith(".dora_scale") or ".lora_magnitude_vector" in k for k in t)
    if dora:
        warn.append(f"DoRA file ({dora} layers with a magnitude vector, kept as they are): rel_error covers the LoRA part only, so judge by renders")
    other = len({k.rsplit(".", 1)[0] for k in t if ".hada_w1" in k or ".lokr_w1" in k})
    if other:
        warn.append(f"{other} LoHa or LoKr layers are kept as they are")
    alpha_for = peft_scale(src, warn)
    svds, orig_rank = {}, 0
    for pre, dk, uk, ak in mods:
        up, down, r = factors(t, dk, uk, ak)
        orig_rank = max(orig_rank, r)
        svds[pre] = ((up, down), thin_svd(up, down))
    over = [r for r in ranks if r > orig_rank]
    ranks = [r for r in ranks if r <= orig_rank]
    if not ranks:
        raise Bad(f"every --rank is above the source rank {orig_rank}: nothing to shrink")
    tot = sum(float((v[1][1] ** 2).sum()) for v in svds.values()) or 1.0
    results = []
    for rank in ranks:
        nt = dict(t)
        kept = err = 0.0
        for pre, dk, uk, ak in mods:
            u, s, vt = svds[pre][1]
            k = min(rank, len(s))
            sq = np.sqrt(s[:k])
            nt[uk] = (u[:, :k] * sq).reshape((t[uk].shape[0], k) + tuple(t[uk].shape[2:]))
            nt[dk] = (sq[:, None] * vt[:k]).reshape((k,) + tuple(t[dk].shape[1:]))
            if ak:
                nt[ak] = np.asarray(float(k), dtype=np.float32).reshape(np.asarray(t[ak]).shape)
            kept += float((s[:k] ** 2).sum())
        name = outdir / f"{src.stem}.r{rank}.{a.dtype}.safetensors"
        m = dict(meta)
        m.update({"ss_network_dim": str(rank), "ss_network_alpha": str(rank), "shrunk_from": src.name})
        st_write(name, nt, m, a.dtype)
        back, _ = st_read(name)
        for pre, dk, uk, ak in mods:
            err += gap2(svds[pre][0], factors(back, dk, uk, ak)[:2])
        res = {"rank": rank, "file": str(name), "bytes": name.stat().st_size,
               "energy_kept": round(kept / tot, 6), "rel_error": round(math.sqrt(err / tot), 6)}
        if alpha_for:
            res["adapter_config"] = {"r": rank, "lora_alpha": alpha_for(rank)}
        results.append(res)
    if alpha_for:
        warn.append("write the adapter_config values (r, lora_alpha) into the adapter_config.json that goes with each file, or it loads at the wrong strength")
    out({"ok": True, "source": str(src), "source_bytes": src.stat().st_size, "modules": len(mods),
         "source_rank": orig_rank, "dtype": a.dtype, "ranks": results, "warn": warn,
         "skipped_ranks": [{"rank": r, "why": f"above source rank {orig_rank}"} for r in over],
         "next": "render the same seeds and prompts with each file and run tw.py compare; keep the smallest rank inside your quality loss"})


# ---------- merge ----------
# harvestwright: inclusionai-uni-merge https://github.com/inclusionAI/Uni-merge tier - 2026-12-25
# Written from the method in arXiv 2612.38977 (a finite-time flow on measured layer inputs), not from its code.
def lora_parts(path, warn):
    """{layer: (up, down, down_key, up_key)} at the strength the file asks for, PEFT's adapter_config.json included."""
    import numpy as np
    p = Path(path)
    f = p / "adapter_model.safetensors" if p.is_dir() else p
    try:
        t, _ = st_read(f)
    except (OSError, ValueError, KeyError) as e:
        raise Bad(f"not a readable safetensors file: {f} ({type(e).__name__})")
    odd = sorted({k.rsplit(".", 1)[-1] for k in t if any(x in k for x in (".lora_mid", "dora_scale", "lora_magnitude", ".hada_", ".lokr_"))})
    if odd:
        raise Bad(f"{f.name} is not a plain LoRA ({', '.join(odd[:3])}): merge reads up and down pairs only")
    cfg = f.parent / "adapter_config.json"
    c = load_json(cfg) if cfg.exists() else {}
    if c.get("rank_pattern") or c.get("alpha_pattern") or c.get("modules_to_save"):
        raise Bad(f"{cfg}: ranks per layer or extra saved layers (rank_pattern, alpha_pattern, modules_to_save) are not handled")
    pairs = list(lora_modules(t))
    rest = sorted(set(t) - {k for _, *ks in pairs for k in ks})
    if rest:
        raise Bad(f"{f.name} also holds {len(rest)} tensors that are not LoRA pairs, e.g. {rest[0]}: merge would drop them (biases, embeddings, half a pair)")
    res = {}
    for pre, dk, uk, ak in pairs:
        if t[dk].ndim != 2 or t[uk].ndim != 2:
            raise Bad(f"{pre} is a convolution: merge handles linear layers only")
        if not t[dk].shape[0] or t[dk].shape[0] != t[uk].shape[1]:
            raise Bad(f"{f.name}: {pre} has rank {t[dk].shape[0]} down and {t[uk].shape[1]} up")
        up, down, r = factors(t, dk, uk, ak)
        if not ak and c.get("lora_alpha") is not None:
            up = up * (c["lora_alpha"] / (math.sqrt(r) if c.get("use_rslora") else r))
        if not (np.isfinite(up).all() and np.isfinite(down).all()):
            raise Bad(f"{f.name}: {pre} holds NaN or infinite numbers")
        res[pre] = (up, down, dk, uk)
    if not res:
        raise Bad(f"no LoRA pairs found in {f}")
    if not c and not any(k.endswith(".alpha") for k in t):
        warn.append(f"{f.name} has no alpha and no adapter_config.json: taken at strength 1")
    return res, c


def flow(parts, tau):
    """New down matrices, one per LoRA, so that on each LoRA's own inputs the merged update answers as that LoRA did alone.
    parts: [(up, down, X)], X = sampled layer inputs (rows x in). Starts at the plain sum and stops after tau."""
    import numpy as np
    xs = []
    for _, _, x in parts:
        x = x.astype(np.float64)
        n = np.linalg.norm(x @ x.T if x.shape[0] < x.shape[1] else x.T @ x)
        xs.append(x / math.sqrt(n) if n else x)
    z = np.vstack(xs)
    h = z.T @ z if z.shape[1] <= z.shape[0] else None
    mul = (lambda m: m @ h) if h is not None else (lambda m: (m @ z.T) @ z)
    v = np.random.default_rng(0).standard_normal(z.shape[1])
    top = 0.0
    for _ in range(200):  # largest eigenvalue of H = z'z, which sets the clock
        v = mul(v)
        n = float(np.linalg.norm(v))
        if not n or abs(n - top) < 1e-7 * n:
            break
        v, top = v / n, n
    if not top:
        return [d for _, d, _ in parts], xs
    # the step is c times f(H), f(w) = (1 - exp(-tau w / top)) / w: a Chebyshev series needs only products with z, where
    # an eigendecomposition of a 5,000 wide layer takes half a minute
    c = np.vstack([(d @ x.T) @ x - mul(d) for (_, d, _), x in zip(parts, xs)])
    half, t = 0.525 * top, tau / top
    deg = int(12 + 6 * math.sqrt(tau))
    k = np.polynomial.chebyshev.chebinterpolate(lambda y: -np.expm1(-t * half * (y + 1 + 1e-15)) / (half * (y + 1 + 1e-15)), deg)
    b1 = b2 = np.zeros_like(c)
    for a in k[:0:-1]:
        b1, b2 = 2 * (mul(b1) / half - b1) - b2 + a * c, b1
    step = mul(b1) / half - b1 - b2 + k[0] * c
    at = np.cumsum([0] + [d.shape[0] for _, d, _ in parts])
    return [d + step[i:j] for (_, d, _), i, j in zip(parts, at, at[1:])], xs


def lora_name(p):
    """What a LoRA is called: its file, or the folder of an adapter_model.safetensors."""
    p = Path(p)
    return (p.parent if p.name == "adapter_model.safetensors" and p.parent.name else p).name.lower()


def cmd_merge(a):
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(k, "4")  # one thread per core on a busy machine: 5 minutes and not done, against half a minute
    try:
        import numpy as np
    except ImportError:
        raise Bad("merge needs numpy (pip install numpy)")
    if len(a.loras) < 2:
        raise Bad("merge needs two or more LoRAs of the same base")
    if not 0 < a.tau <= 1e5:
        raise Bad("--tau is a number above 0 and at most 100000 (100 is the tested value)")
    if a.inputs and a.sum:
        raise Bad("--sum ignores measured inputs: give either --inputs or --sum")
    if not a.sum and len(a.inputs or []) != len(a.loras):
        raise Bad("give --inputs one file per LoRA, in the same order (scripts/lora_inputs.py writes them), or --sum for the plain sum")
    out_f = Path(a.out)
    if out_f.suffix != ".safetensors":
        raise Bad("--out is a .safetensors file")
    if out_f.exists():
        raise Bad(f"{out_f} exists: pick a new name")
    warn, loras, cfgs = [], [], []
    for p in a.loras:
        m, c = lora_parts(p, warn)
        loras.append(m)
        cfgs.append(c)
    bases = sorted({c["base_model_name_or_path"] for c in cfgs if c.get("base_model_name_or_path")})
    if len({b.lower() for b in bases}) > 1:
        raise Bad(f"these LoRAs name different bases ({', '.join(bases)}): a merge of them means nothing")
    xs = []
    for i, p in enumerate(a.inputs or []):
        try:
            x, meta = st_read(p)
        except (OSError, ValueError, KeyError) as e:
            raise Bad(f"not a readable safetensors file: {p} ({type(e).__name__})")
        xs.append(x)
        of = lora_name(meta["lora"].replace(chr(92), "/")) if meta.get("lora") else ""
        if of and of != lora_name(a.loras[i]):
            if of in map(lora_name, a.loras):
                raise Bad(f"{p} holds the inputs of {of}, not of {lora_name(a.loras[i])}: give --inputs in the order of the LoRAs")
            warn.append(f"{p} was recorded with {of} and is used for {lora_name(a.loras[i])}")
    layers = sorted(set().union(*loras))
    if not set.intersection(*(set(m) for m in loras)):
        warn.append("no layer is in all of these LoRAs: check that their layer names follow one style")
    if xs and any(pre not in loras[i] and pre not in xs[i] for pre in layers for i in range(len(loras))):
        warn.append("some LoRAs have no inputs for layers that only the others change, so they have no say there: capture with --all-layers")
    peft = any(uk.endswith("lora_B.weight") for m in loras for *_, uk in m.values())
    if peft and not all(uk.endswith("lora_B.weight") for m in loras for *_, uk in m.values()):
        raise Bad("these LoRAs name their layers in two styles (PEFT and another): no loader reads both from one file")
    ranks = [max(d.shape[0] for _, d, *_ in m.values()) for m in loras]
    nt, off, off_sum, own = {}, [0.0] * len(loras), [0.0] * len(loras), [0.0] * len(loras)
    for pre in layers:
        who = [i for i, m in enumerate(loras) if pre in m]
        shapes = {(loras[i][pre][0].shape[0], loras[i][pre][1].shape[1]) for i in who}
        if len(shapes) > 1:
            raise Bad(f"{pre} has different sizes in these LoRAs: they are not of one base")
        ups, downs = [loras[i][pre][0] for i in who], [loras[i][pre][1] for i in who]
        news = downs
        if xs:
            for i in range(len(loras)):
                x = xs[i].get(pre)
                if (i in who or x is not None) and (x is None or x.ndim != 2 or x.shape[1] != downs[0].shape[1] or not np.isfinite(x).all() or not x.any()):
                    raise Bad(f"{a.inputs[i]} has no usable inputs for {pre}: capture them again with this LoRA")
            # a LoRA without this layer still wants it left alone: it takes part with an update of nothing
            some = [i for i in range(len(loras)) if xs[i].get(pre) is not None]
            parts = [loras[i][pre][:2] + (xs[i][pre],) if i in who else (np.zeros((ups[0].shape[0], 1)), np.zeros((1, downs[0].shape[1])), xs[i][pre]) for i in some]
            got, nx = flow(parts, a.tau)
            news = [got[some.index(i)] for i in who]
            for i, x in zip(some, nx):
                alone = loras[i][pre][0] @ (loras[i][pre][1] @ x.T) if i in who else 0.0
                own[i] += float(np.sum(np.square(alone)))
                off[i] += float(np.sum(np.square(sum(u @ (d @ x.T) for u, d in zip(ups, news)) - alone)))
                off_sum[i] += float(np.sum(np.square(sum(u @ (d @ x.T) for u, d in zip(ups, downs)) - alone)))
        if peft:  # one rank for the whole file: PEFT builds every layer from the r in adapter_config.json
            ups = [np.hstack([u, np.zeros((u.shape[0], ranks[i] - u.shape[1]))]) for i, u in zip(who, ups)] + [np.zeros((ups[0].shape[0], sum(r for i, r in enumerate(ranks) if i not in who)))]
            news = [np.vstack([d, np.zeros((ranks[i] - d.shape[0], d.shape[1]))]) for i, d in zip(who, news)] + [np.zeros((sum(r for i, r in enumerate(ranks) if i not in who), downs[0].shape[1]))]
        up, down = np.hstack(ups), np.vstack(news)
        _, _, dk, uk = loras[who[0]][pre]
        nt[uk], nt[dk] = up, down
        if not peft:
            nt[pre + ".alpha"] = np.asarray(float(down.shape[0]), dtype=np.float32)
    top = max(float(np.abs(v).max()) for v in nt.values())
    if not top <= (65504 if a.dtype == "fp16" else 3e38):
        raise Bad(f"the largest merged number is {top:.3g}, too large for {a.dtype}" + (": use --dtype fp32" if a.dtype == "fp16" else ""))
    out_f.parent.mkdir(parents=True, exist_ok=True)
    st_write(out_f, nt, {"merged_from": json.dumps([Path(p).name for p in a.loras]), "merge_tau": "sum" if a.sum else str(a.tau)}, a.dtype)
    rank = sum(ranks)
    res = {"ok": True, "file": str(out_f), "bytes": out_f.stat().st_size, "layers": len(layers), "rank": rank, "how": "sum" if a.sum else f"flow, tau {a.tau:g}", "warn": warn}
    if xs:
        res["off_target"] = [{"lora": str(p), "plain_sum": round(math.sqrt(s / o), 4) if o else None, "merged": round(math.sqrt(m / o), 4) if o else None}
                             for p, s, m, o in zip(a.loras, off_sum, off, own)]
    if peft:
        # only what describes the base: a list of layers to include or skip belongs to one LoRA and would hide the others' layers
        c = {k: v for g in reversed(cfgs) for k, v in g.items() if k in ("base_model_name_or_path", "revision", "task_type", "fan_in_fan_out", "inference_mode")}
        c.update({"peft_type": "LORA", "r": rank, "lora_alpha": rank, "use_rslora": False, "target_modules": sorted({n.rsplit(".", 1)[-1] for n in layers})})
        cj = out_f.parent / "adapter_config.json"
        if cj.exists():
            warn.append(f"{cj} was there already and is kept: this file needs r {rank} and lora_alpha {rank}")
        else:
            save_json(cj, c)
        if out_f.name != "adapter_model.safetensors":
            warn.append("PEFT looks for the name adapter_model.safetensors")
    res["next"] = "score the merged file on every LoRA's own held-out items beside that LoRA alone; a weaker task means fewer LoRAs per file"
    out(res)


# ---------- leak ----------
def tracked_files(root):
    try:
        s = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout  # -z: no quoting of non-ASCII names
        return [root / f for f in s.decode("utf-8", "surrogateescape").split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in root.rglob("*") if p.is_file() and not {".git", "__pycache__", ".venv", "node_modules"} & set(p.parts)]


def leak_terms():
    for p in (home() / "leak-terms.txt", Path.home() / ".trainwright" / "leak-terms.txt"):
        if p.exists():
            return [t.strip() for t in p.read_text(encoding="utf-8").splitlines()
                    if t.strip() and not t.startswith("#")], str(p)
    return None, None


def readable(data):
    """(text, is it text at all): every byte is looked at, whatever the encoding."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16"), True
        except UnicodeDecodeError:
            pass
    try:
        return data.decode("utf-8"), True
    except UnicodeDecodeError:
        return data.decode("latin-1"), b"\0" not in data[:4096]


def cmd_leak(a):
    root = Path(a.root).resolve()
    if not root.is_dir():
        raise Bad(f"{root} is not a folder")
    terms, src = leak_terms()
    if terms is None and not a.allow_no_terms:
        out({"ok": False, "fail": ["no leak-terms.txt in TRAINWRIGHT_HOME: the scan would prove nothing"]}, 2)
    hits, seen = [], 0
    for f in tracked_files(root):
        if not f.is_file():
            continue
        seen += 1
        rel, ext = f.relative_to(root).as_posix(), f.suffix.lower()
        if ext in MEDIA_EXT and not (ext in IMAGE_EXT and rel.startswith((".github/images/", ".claude-plugin/"))):
            hits.append({"file": rel, "why": "media or weights file"})
            continue
        text, plain = readable(f.read_bytes())
        for ip in IPV4.findall(text) if plain and ext not in MEDIA_EXT else []:
            if ip not in IP_OK and all(int(p) <= 255 for p in ip.split(".")) and not ip.startswith("0."):
                hits.append({"file": rel, "why": f"IP address {ip}"})
        if any(m.lower() not in NOBODY for m in HOME_DIR.findall(text)):
            hits.append({"file": rel, "why": "a home folder with a user name in it"})
        low = text.lower()
        for i, t in enumerate(terms or [], 1):
            if t.lower() in low and (plain or len(t) > 4):  # short terms turn up in compressed picture data by chance
                hits.append({"file": rel, "why": f"sidecar term #{i}"})
    out({"ok": not hits, "files": seen, "terms_from": src, "hits": hits}, 2 if hits else 0)


class Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse's own exit code 2 would read as "a gate refused"
        raise Bad(f"{message} ({self.format_usage().strip()})")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = []
    if argv[:1] == ["run"] and "--" in argv:
        i = argv.index("--")
        argv, command = argv[:i], argv[i + 1:]
    ap = Parser(prog="tw.py")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("new", help="write a new recipe record to fill in"); p.add_argument("kind"); p.add_argument("name"); p.add_argument("--out"); p.add_argument("--force", action="store_true"); p.set_defaults(f=cmd_new)
    p = sp.add_parser("hash", help="SHA-256 of a file or folder; --into adds it to a recipe"); p.add_argument("path"); p.add_argument("--manifest", action="store_true"); p.add_argument("--source"); p.add_argument("--into"); p.set_defaults(f=cmd_hash)
    p = sp.add_parser("check", help="gates before a run: licence, consent, hashes, output folder, disk, GPU"); p.add_argument("recipe"); p.add_argument("--shallow", action="store_true"); p.set_defaults(f=cmd_check)
    p = sp.add_parser("config", help="write the trainer's config file from a recipe"); p.add_argument("recipe"); p.add_argument("--trainer"); p.add_argument("--out"); p.set_defaults(f=cmd_config)
    p = sp.add_parser("run", help="start the trainer for a recipe and record how the run ended"); p.add_argument("recipe"); p.add_argument("config", nargs="?"); p.add_argument("--dry", action="store_true"); p.add_argument("--steps", type=int, help=argparse.SUPPRESS); p.set_defaults(f=cmd_run, command=command)
    p = sp.add_parser("record", help="add scores, the picked checkpoint and file hashes to a recipe"); p.add_argument("recipe"); p.add_argument("--score", action="append"); p.add_argument("--pick"); p.add_argument("--files", nargs="*"); p.add_argument("--vocab", type=int); p.set_defaults(f=cmd_record)
    p = sp.add_parser("rerun", help="a new recipe with the same settings, to repeat or lengthen a run"); p.add_argument("recipe"); p.add_argument("name"); p.add_argument("--steps", type=int); p.set_defaults(f=cmd_rerun)
    p = sp.add_parser("diff", help="what differs between two recipes; --weights asks whether two files are the same run"); p.add_argument("a"); p.add_argument("b"); p.add_argument("--weights", action="store_true"); p.set_defaults(f=cmd_diff)
    p = sp.add_parser("compare", help="two models on the same items: McNemar's test on the per-item results"); p.add_argument("a"); p.add_argument("b"); p.add_argument("--paired", action="store_true"); p.add_argument("--pairs", type=int, default=1); p.set_defaults(f=cmd_compare)
    p = sp.add_parser("slices", help="pass rate per attribute value with 95 percent intervals; names the weak ones"); p.add_argument("results"); p.add_argument("--min-n", type=int, default=10); p.add_argument("--z", type=float, default=1.96); p.add_argument("--threshold", type=float, default=0.5); p.add_argument("--save-to"); p.set_defaults(f=cmd_slices)
    p = sp.add_parser("shrink", help="smaller copies of a LoRA by rank, with size and error of each"); p.add_argument("lora"); p.add_argument("--rank", default="1,4,16"); p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16"); p.add_argument("--out"); p.set_defaults(f=cmd_shrink)
    p = sp.add_parser("merge", help="several LoRAs of one base in one file, fitted on measured layer inputs"); p.add_argument("loras", nargs="+"); p.add_argument("--inputs", nargs="+"); p.add_argument("--sum", action="store_true"); p.add_argument("--tau", type=float, default=100.0); p.add_argument("--out", required=True); p.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32"); p.set_defaults(f=cmd_merge)
    p = sp.add_parser("leak", help="search the tracked files for names and paths that must stay private"); p.add_argument("--root", default="."); p.add_argument("--allow-no-terms", action="store_true"); p.set_defaults(f=cmd_leak)
    try:
        a = ap.parse_args(argv)
        a.f(a)
    except Bad as e:
        out({"ok": False, "error": str(e)}, 1)
    except OSError as e:
        out({"ok": False, "error": f"{e.strerror or e}: {e.filename or ''}".strip(": ")}, 1)
    except (KeyError, TypeError, AttributeError) as e:
        tb = e.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        out({"ok": False, "error": f"a field is missing or has the wrong shape in the input: {type(e).__name__} {e} (line {tb.tb_lineno})"}, 1)


if __name__ == "__main__":
    main()
