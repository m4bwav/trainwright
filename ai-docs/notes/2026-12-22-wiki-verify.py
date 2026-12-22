"""Run every example of the trainwright wiki against tw.py 0.6.0 and print it.

Usage: python ai-docs/notes/2026-12-22-wiki-verify.py > ai-docs/notes/2026-12-22-wiki-verify.out.txt
Works in a fresh temporary folder with a throwaway TRAINWRIGHT_HOME and shows that folder as <tmp>. Needs numpy (shrink
and diff --weights). No trainer is started: train.py below writes a small made-up LoRA from the seed it is given.
Then check the pages: wikiwright.py outputs <wiki folder> <this output>
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TW = REPO / "skills" / "trainwright" / "scripts" / "tw.py"
tmp = Path(tempfile.mkdtemp(prefix="twwiki-")).resolve()
home = tmp / "home"
home.mkdir()
(home / "hosts.json").write_text(json.dumps({
    "disk_floor_gb": 1,
    "trainers": {"ai-toolkit": {"python": "/opt/ai-toolkit/venv/bin/python", "entry": "/opt/ai-toolkit/run.py"}}}))
(home / "leak-terms.txt").write_text("# one private term per line\nsecret-host-name\n")
env = dict(os.environ, TRAINWRIGHT_HOME=str(home), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")


def masked(text):
    for form in (str(tmp).replace("\\", "\\\\"), str(tmp), tmp.as_posix()):
        text = text.replace(form, "<tmp>")
    return text.rstrip()


def tw(label, *args):
    p = subprocess.run([sys.executable, str(TW), *args], cwd=tmp, env=env, capture_output=True, text=True, encoding="utf-8")
    shown = " ".join(f'"{a}"' if " " in a else a for a in args)
    print(f"=== {label}\n$ python tw.py {shown}\n{masked(p.stdout + p.stderr)}\nexit {p.returncode}\n")


def show(label, name):
    print(f"=== {label}\n{masked((tmp / name).read_text(encoding='utf-8'))}\n")


def edit(name, fn):
    p = tmp / name
    r = json.loads(p.read_text(encoding="utf-8"))
    fn(r)
    p.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")


def rows(name, items):
    (tmp / name).write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")


# a stand-in base file, two pictures with captions, and a stand-in for a trainer
(tmp / "base.safetensors").write_bytes(b"stand-in base weights")
ds = tmp / "datasets" / "my-style"
ds.mkdir(parents=True)
for i in (1, 2):
    (ds / f"img{i}.png").write_bytes(b"png%d" % i)
    (ds / f"img{i}.txt").write_text(f"mystyle, picture {i}")
(tmp / "train.py").write_text(
    f"import sys\nfrom pathlib import Path\nsys.path.insert(0, {str(REPO / 'tests')!r})\nimport lora_fixture\n"
    "out = Path(sys.argv[1])\nout.parent.mkdir(parents=True, exist_ok=True)\n"
    "lora_fixture.make(out, seed=int(sys.argv[2]))\nprint('wrote', out.name)\n")
RECIPE = "my-style.recipe.json"

print(f"tw.py of trainwright {json.loads((REPO / '.claude-plugin' / 'plugin.json').read_text(encoding='utf-8'))['version']}, "
      f"Python {sys.version.split()[0]}, {sys.platform}\n")

# Getting started
tw("new", "new", "image-lora", "my-style")
tw("new-exists", "new", "image-lora", "my-style")
tw("new-badkind", "new", "audio", "x")
show("skeleton", RECIPE)
tw("check-empty", "check", RECIPE, "--shallow")
tw("hash-base", "hash", "base.safetensors")
tw("hash-base-into", "hash", "base.safetensors", "--into", RECIPE)
tw("hash-manifest", "hash", "datasets/my-style", "--manifest", "--source", "own photos")
tw("hash-manifest-into", "hash", "datasets/my-style", "--manifest", "--source", "own photos", "--into", RECIPE)


def by_hand(r):
    r["base"].update(name="Z-Image", arch="zimage", licence="apache-2.0")
    r["dataset"]["licence"] = "own"
    r["config"]["trigger"] = "mystyle"
    r["output"]["dir"] = "output/my-style"


edit(RECIPE, by_hand)
tw("check-clean", "check", RECIPE, "--shallow")
tw("config", "config", RECIPE)
show("config-yaml", "my-style.ai-toolkit.yaml")
tw("config-kohya", "config", RECIPE, "--trainer", "kohya")
tw("run-dry", "run", RECIPE, "my-style.ai-toolkit.yaml", "--dry")
tw("run-steps", "run", RECIPE, "my-style.ai-toolkit.yaml", "--steps", "5")
tw("smoke", "rerun", RECIPE, "my-style-smoke", "--steps", "5")

# gates that refuse or warn, each on a fresh copy
CASES = {
    "gate-sell-nc": lambda r: r.update(use="sellable") or r["base"].update(name="Qwen-Image 2.1", arch="qwen_image_2", licence="qwen-research"),
    "gate-sell-conditions": lambda r: r.update(use="sellable") or r["base"].update(name="Krea 2", arch="krea2", licence="krea-2-community"),
    "gate-sell-unknown": lambda r: r.update(use="sellable") or r["base"].update(name="Some base", licence="house-licence"),
    "gate-data-licence": lambda r: r.update(use="public-release") or r["dataset"].update(licence=""),
    "gate-consent": lambda r: r["dataset"].update(subject="a friend"),
    "gate-strength": lambda r: r["eval"].update(strengths=[0.6, 1.0]),
    "gate-name": lambda r: r["output"].update(dir="output/other-name"),
    "gate-gated": lambda r: r["base"].update(gated=True),
}
for label, fn in CASES.items():
    shutil.copy(tmp / RECIPE, tmp / "gate.recipe.json")
    edit("gate.recipe.json", lambda r: r.update(name="my-style") or fn(r))
    tw(label, "check", "gate.recipe.json", "--shallow")
shutil.copy(tmp / RECIPE, tmp / "gate.recipe.json")
(ds / "img3.png").write_bytes(b"png3")
(ds / "img1.txt").write_text("mystyle, a new caption")
tw("gate-files", "check", "gate.recipe.json")
(ds / "img3.png").unlink()
(ds / "img1.txt").write_text("mystyle, picture 1")

# a run through the stand-in trainer, its record, and reruns
tw("run-command", "run", RECIPE, "--", "python", "train.py", "output/my-style/my-style.safetensors", "42")
tw("gate-collision", "check", RECIPE, "--shallow")
tw("record", "record", RECIPE, "--score", "style_match=0.82", "--score", "note=best at 300", "--pick", "step_300",
   "--files", "output/my-style/my-style.safetensors")
tw("rerun", "rerun", RECIPE, "my-style-r2")
tw("run-r2", "run", "my-style-r2.recipe.json", "--", "python", "train.py", "output/my-style-r2/my-style-r2.safetensors", "42")
tw("diff-weights", "diff", RECIPE, "my-style-r2.recipe.json", "--weights")
tw("rerun-r3", "rerun", RECIPE, "my-style-r3")
tw("run-r3", "run", "my-style-r3.recipe.json", "--", "python", "train.py", "output/my-style-r3/my-style-r3.safetensors", "7")
tw("diff-weights-seed", "diff", RECIPE, "my-style-r3.recipe.json", "--weights")
edit("my-style-r2.recipe.json", lambda r: r["config"].update(lr=5e-5))
tw("diff", "diff", RECIPE, "my-style-r2.recipe.json")

# results per item: 300 pictures, two checkpoints
rows("step200.jsonl", ({"id": i, "correct": i % 10 < 7} for i in range(300)))
rows("step600.jsonl", ({"id": i, "correct": i % 50 == 8 or (i % 10 < 7 and i % 12 != 1)} for i in range(300)))
tw("compare", "compare", "--paired", "step200.jsonl", "step600.jsonl")
rows("sheet.jsonl", ({"attrs": {"light": "night" if i % 4 == 0 else "day", "view": "side" if i % 25 == 0 else "front"},
                      "pass": i % 4 != 0 or i % 3 == 0} for i in range(120)))
tw("slices", "slices", "sheet.jsonl")
tw("shrink", "shrink", "output/my-style/my-style.safetensors", "--rank", "1,4,8", "--out", "small")
tw("record-chance", "record", "my-style-r3.recipe.json", "--score", "eval_loss=10.9", "--vocab", "65536")

# leak scan of a small folder that is no git repository
rep = tmp / "repo"
rep.mkdir()
(rep / "README.md").write_text("Runs next to secret-host-name.\n")
(rep / "lora.safetensors").write_bytes(b"x")
tw("leak", "leak", "--root", "repo")
(home / "leak-terms.txt").unlink()
env["USERPROFILE"] = env["HOME"] = str(home)  # else the reader's own ~/.trainwright/leak-terms.txt would be found
tw("leak-noterms", "leak", "--root", "repo")
tw("leak-allow", "leak", "--root", "repo", "--allow-no-terms")
(home / "hosts.json").unlink()
tw("run-nohost", "run", "my-style-smoke.recipe.json", "my-style.ai-toolkit.yaml", "--dry")
shutil.rmtree(tmp, ignore_errors=True)
