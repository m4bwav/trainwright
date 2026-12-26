"""Known answers for tw.py and the ComfyUI job node.

Every test feeds an input whose right answer is known: what the trainers' own source reads, what a licence says,
what a matrix of known rank must give back. Set TW_SCRIPT and TW_NODE to run the same tests on another copy.
"""
import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "trainwright"
TW = Path(os.environ.get("TW_SCRIPT") or SKILL / "scripts" / "tw.py")
NODE = Path(os.environ.get("TW_NODE") or SKILL / "comfyui" / "trainwright_nodes" / "__init__.py")


def run(*args, env=None, cwd=None, timeout=120):
    e = dict(os.environ, **(env or {}))
    p = subprocess.run([sys.executable, "-B", str(TW), *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=e, cwd=cwd, timeout=timeout)
    try:
        return p.returncode, json.loads(p.stdout)
    except json.JSONDecodeError:
        return p.returncode, {"raw": p.stdout + p.stderr}


def scalar(s):
    s = s.strip()
    if s in ("true", "false"):
        return s == "true"
    if s == "null":
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        try:
            return float(s)
        except ValueError:
            return s


def load_yaml(text):
    """Just enough YAML for the files tw.py writes: nested maps, lists of maps or scalars."""
    lines = [(len(x) - len(x.lstrip()), x.strip()) for x in text.splitlines() if x.strip()]

    def block(i, ind):
        if lines[i][1].startswith("- "):
            seq = []
            while i < len(lines) and lines[i][0] == ind and lines[i][1].startswith("- "):
                body = lines[i][1][2:]
                if ": " in body or body.endswith(":"):
                    lines[i] = (ind + 2, body)
                    v, i = block(i, ind + 2)
                else:
                    v, i = scalar(body), i + 1
                seq.append(v)
            return seq, i
        d = {}
        while i < len(lines) and lines[i][0] == ind and not lines[i][1].startswith("- "):
            k, _, v = lines[i][1].partition(":")
            if v.strip():
                d[k] = scalar(v)
                i += 1
            else:
                d[k], i = block(i + 1, lines[i + 1][0])
        return d, i

    return block(0, lines[0][0])[0]


class Base(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.d = Path(self.td.name).resolve()
        self.home = self.d / "home"
        self.home.mkdir()
        self.hosts({})
        self.env = {"TRAINWRIGHT_HOME": str(self.home)}
        self.ds = self.d / "ds"
        self.ds.mkdir()
        for i in range(3):
            (self.ds / f"{i}.png").write_bytes(b"img%d" % i)
            (self.ds / f"{i}.txt").write_text("a caption")
        self.base = self.d / "base.safetensors"
        self.base.write_bytes(b"weights")

    def tearDown(self):
        self.td.cleanup()

    def hosts(self, extra):
        (self.home / "hosts.json").write_text(json.dumps(dict({"disk_floor_gb": 0}, **extra)), encoding="utf-8")

    def make(self, name="r", kind="image-lora", use="personal", **over):
        """A recipe that passes every gate; over: section__key=value."""
        rp = self.d / f"{name}.recipe.json"
        code, o = run("new", kind, name, "--out", rp, "--force", env=self.env)
        self.assertEqual(code, 0, o)
        r = self.read(rp)
        _, h = run("hash", self.base)
        _, m = run("hash", self.ds, "--manifest", "--source", "own photos")
        r["use"] = use
        r["base"].update(name="z-image-base", path=str(self.base), sha256=h["sha256"], licence="apache-2.0", arch="zimage")
        r["dataset"].update(root=str(self.ds), items=m["items"], licence="own")
        r["output"]["dir"] = str(self.d / "out" / name)
        for k, v in over.items():
            sect, key = k.split("__")
            r[sect][key] = v
        self.write(rp, r)
        return rp

    def read(self, p):
        return json.loads(Path(p).read_text(encoding="utf-8"))

    def write(self, p, o):
        Path(p).write_text(json.dumps(o), encoding="utf-8")

    def check(self, rp):
        return run("check", rp, env=self.env)

    def fails(self, rp, *words):
        """The gates refuse, and one reason holds every word."""
        code, o = self.check(rp)
        self.assertEqual(code, 2, o)
        self.assertTrue(any(all(w.lower() in f.lower() for w in words) for f in o["fail"]), (words, o))
        return o

    def passes(self, rp):
        code, o = self.check(rp)
        self.assertEqual(code, 0, o)
        return o

    def config(self, rp, *more):
        code, o = run("config", rp, "--trainer", "ai-toolkit", *more, env=self.env)
        self.assertEqual(code, 0, o)
        return load_yaml(Path(o["config"]).read_text(encoding="utf-8"))["config"]["process"][0], o

    def jsonl(self, name, rows):
        p = self.d / name
        p.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows), encoding="utf-8")
        return p


class AiToolkitConfig(Base):
    """Keys as ai-toolkit 0.14.4 reads them (jobs/process/BaseTrainProcess.py, toolkit/config_modules.py)."""

    def test_the_seed_is_written_where_the_trainer_reads_it(self):
        p, _ = self.config(self.make(config__seed=1234))
        self.assertEqual(p.get("training_seed"), 1234)
        self.assertNotIn("seed", p["train"])  # a key the trainer never reads looks like a seeded run
        self.assertEqual(p["sample"]["seed"], 1234)

    def test_older_models_train_with_ddpm_and_unquantized(self):
        for arch in ("sdxl", "sd1"):
            p, _ = self.config(self.make(base__arch=arch))
            self.assertEqual((p["train"]["noise_scheduler"], p["sample"]["sampler"]), ("ddpm", "ddpm"), arch)
            self.assertFalse(p["model"]["quantize"], arch)
            self.assertNotIn("timestep_type", p["train"], arch)

    def test_flow_models_get_the_trainers_own_defaults(self):
        for arch, qtype, qtype_te, step in (("zimage", "qfloat8", "qfloat8", "weighted"),
                                            ("qwen_image_2", "convrot8", "convrot8", "shift"),
                                            ("krea2", "qfloat8", "qfloat8", "linear"),
                                            ("minimax_h3", "convrot8", "nvfp4", "shift"),
                                            ("wan22_14b:t2v", "qfloat8", "qfloat8", "linear"),
                                            ("hidream", "qfloat8", "qfloat8", "shift")):
            p, _ = self.config(self.make(base__arch=arch))
            got = (p["model"]["qtype"], p["model"]["qtype_te"], p["train"]["timestep_type"], p["train"]["noise_scheduler"])
            self.assertEqual(got, (qtype, qtype_te, step, "flowmatch"), arch)

    def test_a_variant_can_differ_from_its_family(self):
        small, _ = self.config(self.make(base__arch="wan21:1b"))
        large, _ = self.config(self.make(base__arch="wan21:14b"))
        self.assertEqual((small["model"]["quantize"], small["model"]["quantize_te"], large["model"]["quantize"]), (False, True, True))

    def test_a_small_learning_rate_is_still_a_number(self):
        rp = self.make(config__lr=0.00005)
        _, o = self.config(rp)
        self.assertIn("lr: 5.0e-05\n", Path(o["config"]).read_text(encoding="utf-8"))  # YAML 1.1 reads 5e-05 as text

    def test_a_setting_in_the_recipe_wins_over_the_default(self):
        p, _ = self.config(self.make(config__quant="uint4", config__timestep_type="sigmoid", config__guidance=3.5))
        self.assertEqual((p["model"]["qtype"], p["train"]["timestep_type"], p["sample"]["guidance_scale"]), ("uint4", "sigmoid", 3.5))

    def test_the_recipe_keeps_the_settings_that_were_chosen(self):
        rp = self.make(base__arch="qwen_image_2")
        self.config(rp)
        c = self.read(rp)["config"]
        self.assertEqual((c["quant"], c["timestep_type"], c["noise_scheduler"]), ("convrot8", "shift", "flowmatch"))

    def test_a_quant_name_the_trainer_does_not_know_is_refused(self):
        for bad in ("fp8", "4bit", "nf4"):
            code, o = run("config", self.make(config__quant=bad), "--trainer", "ai-toolkit", env=self.env)
            self.assertEqual(code, 1, (bad, o))
            self.assertIn("quant", o["error"])

    def test_gradient_accumulation_counts_optimizer_steps(self):
        p, _ = self.config(self.make(config__grad_accum=8))
        self.assertEqual(p["train"].get("gradient_accumulation"), 8)
        self.assertNotIn("gradient_accumulation_steps", p["train"])  # the legacy key counts every micro-step

    def test_video_samples_are_videos(self):
        p, _ = self.config(self.make(kind="video-lora", base__arch="wan22_5b", config__frames=41))
        self.assertEqual((p["datasets"][0]["num_frames"], p["sample"].get("num_frames")), (41, 41))

    def test_relative_paths_are_made_absolute(self):
        rp = self.make(dataset__root="ds", base__path="base.safetensors", output__dir="out/r")
        code, o = run("config", rp, "--trainer", "ai-toolkit", env=self.env, cwd=self.d)
        self.assertEqual(code, 0, o)
        p = load_yaml(Path(self.d / o["config"]).read_text(encoding="utf-8"))["config"]["process"][0]
        self.assertEqual(Path(p["training_folder"]), self.d / "out")
        self.assertEqual(Path(p["datasets"][0]["folder_path"]), self.ds)
        self.assertEqual(Path(p["model"]["name_or_path"]), self.base)

    def test_extra_trainer_settings_pass_through(self):
        extra = {"train": {"cache_text_embeddings": True}, "model": {"assistant_lora_path": "x/adapter.safetensors"},
                 "network": {"network_kwargs": {"only_if_contains": ["layers.2"]}}}
        p, _ = self.config(self.make(config__extra=extra))
        self.assertIs(p["train"].get("cache_text_embeddings"), True)
        self.assertEqual(p["model"].get("assistant_lora_path"), "x/adapter.safetensors")
        self.assertEqual(p["network"].get("network_kwargs"), {"only_if_contains": ["layers.2"]})
        self.assertEqual(p["network"]["linear"], 16)


class Gates(Base):
    def test_an_empty_output_folder_is_refused(self):
        self.fails(self.make(output__dir=""), "output.dir", "empty")

    def test_the_folder_the_trainer_really_writes_to_is_checked(self):
        # ai-toolkit writes to <training_folder>/<name>; this recipe points at another, empty folder
        rp = self.make(name="style-b", output__dir=str(self.d / "out" / "style-a"))
        (self.d / "out" / "style-b").mkdir(parents=True)
        (self.d / "out" / "style-b" / "style-b.safetensors").write_bytes(b"old run")
        self.fails(rp, "style-b", "output.dir")

    def test_a_file_added_after_the_manifest_is_noticed(self):
        rp = self.make()
        (self.ds / "sub").mkdir()
        (self.ds / "sub" / "later.webp").write_bytes(b"new")
        self.fails(rp, "later.webp", "manifest")

    def test_files_the_trainer_makes_itself_are_not_dataset_files(self):
        rp = self.make()
        for f in ("_latent_cache/0_x.safetensors", "_t_e_cache/0_y.safetensors", "_controls/0.depth.jpg", ".aitk_size.json",
                  ".thumbs/0.jpg"):
            (self.ds / f).parent.mkdir(exist_ok=True)
            (self.ds / f).write_bytes(b"cache")
        self.passes(rp)

    def test_the_manifest_holds_every_kind_of_media(self):
        names = ["a.mov", "b.webm", "c.mkv", "d.avi", "e.m4v", "f.ogg", "g.m4a", "h.bmp", "i.JPG", "j.caption", "k.json", "l.parquet"]
        for n in names:
            (self.ds / n).write_bytes(b"x")
        (self.ds / "notes.docx").write_bytes(b"x")
        code, o = run("hash", self.ds, "--manifest", "--source", "own")
        files = {i["file"] for i in o["items"]}
        self.assertEqual([n for n in names if n not in files], [])
        self.assertEqual(o.get("left_out"), ["notes.docx"])

    def test_a_missing_or_empty_folder_is_an_error(self):
        (self.d / "none").mkdir()
        for p in (self.d / "nowhere", self.d / "none"):
            code, o = run("hash", p, "--manifest", "--source", "own")
            self.assertEqual(code, 1, o)

    def test_hash_fills_the_recipe(self):
        rp = self.d / "n.recipe.json"
        run("new", "image-lora", "n", "--out", rp, env=self.env)
        code, o = run("hash", self.ds, "--manifest", "--source", "own photos", "--into", rp)
        self.assertEqual(code, 0, o)
        code, o = run("hash", self.base, "--into", rp)
        self.assertEqual(code, 0, o)
        r = self.read(rp)
        self.assertEqual((len(r["dataset"]["items"]), Path(r["dataset"]["root"])), (6, self.ds))
        self.assertEqual((r["dataset"]["items"][0]["source"], Path(r["base"]["path"])), ("own photos", self.base))
        self.assertEqual(r["base"]["sha256"], hashlib.sha256(b"weights").hexdigest())

    def test_a_new_manifest_keeps_the_sources_already_written(self):
        rp = self.make()
        r = self.read(rp)
        r["dataset"]["items"][0]["source"] = "a friend, by mail"
        self.write(rp, r)
        (self.ds / "9.png").write_bytes(b"nine")
        code, o = run("hash", self.ds, "--manifest", "--into", rp)
        self.assertEqual(code, 0, o)
        items = {i["file"]: i["source"] for i in self.read(rp)["dataset"]["items"]}
        self.assertEqual((items["0.png"], items["9.png"]), ("a friend, by mail", ""))
        self.fails(rp, "9.png", "source")

    def test_a_replaced_base_file_is_noticed(self):
        rp = self.make()
        self.base.write_bytes(b"another model")
        self.fails(rp, "base", "changed")

    def test_a_missing_base_file_is_noticed(self):
        self.fails(self.make(base__path=str(self.d / "gone.safetensors")), "base", "not found")
        self.passes(self.make(base__path="Tongyi-MAI/Z-Image", base__sha256="f" * 64))  # a Hugging Face id is no path

    def test_a_folder_model_has_a_hash(self):
        f = self.d / "diffusers"
        (f / "transformer").mkdir(parents=True)
        (f / "transformer" / "w.safetensors").write_bytes(b"1")
        code, a = run("hash", f)
        self.assertEqual(code, 0, a)
        (f / "transformer" / "w.safetensors").write_bytes(b"2")
        self.assertNotEqual(a["sha256"], run("hash", f)[1]["sha256"])

    def test_licences(self):
        ok, no = 0, 2
        for base, data, use, want in (
                ("apache-2.0", "own", "sellable", ok), ("MIT", "CC0", "sellable", ok), ("CreativeML OpenRAIL++-M", "CC BY 4.0", "sellable", ok),
                ("Qwen Research License", "own", "sellable", no), ("CircleStone Non-Commercial v1.2", "own", "sellable", no),
                ("flux-1-dev-non-commercial-license", "own", "sellable", no), ("apache-2.0", "CC BY-NC-SA 4.0", "sellable", no),
                ("other", "own", "sellable", no), ("unknown", "own", "sellable", no), ("apache-2.0", "", "sellable", no),
                ("Krea 2 Community License", "own", "sellable", no), ("LTX-2.x Community License", "own", "sellable", no),
                ("licensed: commercial contract no. 7", "own", "sellable", ok),
                ("apache-2.0", "CC BY-NC 4.0", "public-release", ok),  # shared free of charge under the same licence
                ("apache-2.0", "CC BY-ND 4.0", "public-release", no),  # no-derivatives: nothing adapted may be passed on
                ("apache-2.0", "", "public-release", no), ("Qwen Research License", "own", "personal", ok), ("other", "", "personal", ok)):
            code, o = self.check(self.make(use=use, base__licence=base, dataset__licence=data))
            self.assertEqual(code, want, (base, data, use, o))

    def test_non_commercial_data_warns_on_a_free_release(self):
        _, o = self.check(self.make(use="public-release", dataset__licence="CC BY-NC 4.0"))
        self.assertTrue(any("same licence" in w for w in o["warn"]), o)

    def test_conditions_that_were_read_open_a_community_licence(self):
        rp = self.make(use="sellable", base__licence="Krea 2 Community License", base__name="Krea 2 Raw", base__arch="krea2")
        o = self.fails(rp, "terms_ok")
        self.assertTrue(any("1M" in f for f in o["fail"]), o)
        r = self.read(rp)
        r["base"]["terms_ok"] = "2026-12-22: revenue under $1M, the name starts with Krea"
        self.write(rp, r)
        self.passes(rp)

    def test_the_owners_own_bans_come_from_hosts_json(self):
        self.hosts({"banned_for_sale": ["krea 2"], "avoid_bases": ["llama"]})
        rp = self.make(use="sellable", base__name="Krea-2-Raw", base__licence="licensed: contract 7", base__terms_ok="read")
        self.fails(rp, "banned_for_sale")
        self.hosts({"banned_for_sale": "krea 2", "avoid_bases": ["llama"]})  # one name without the brackets
        self.fails(rp, "banned_for_sale")
        self.passes(self.make(name="s", use="sellable"))
        o = self.passes(self.make(base__name="Llama-9-8B"))
        self.assertTrue(any("avoid_bases" in w for w in o["warn"]), o)

    def test_a_licence_that_leaves_out_countries_is_named(self):
        for name, country in (("MiniMax-H3", "United States"), ("HunyuanVideo-1.5", "South Korea")):
            o = self.passes(self.make(base__name=name, base__licence="community"))
            self.assertTrue(any(country in w for w in o["warn"]), (name, o))

    def test_consent_needs_a_date_and_a_person(self):
        for consent, want in (("self", 0), ("granted:2026-11-02 the speaker, by mail", 0), ("licensed: voice pack terms", 0),
                              ("granted:2026-11-02", 2), ("granted:2026-13-45 somebody", 2), ("granted:2999-01-01 somebody", 2),
                              ("yes", 2), ("licensed:", 2), ("", 2)):
            code, o = self.check(self.make(dataset__subject="a speaker", dataset__consent=consent))
            self.assertEqual(code, want, (consent, o))

    def test_a_voice_seed_voxcpm_cannot_use_is_named(self):
        rp = self.make(kind="voice", dataset__subject="me", dataset__consent="self", config__seed=7)
        self.assertTrue(any("42" in w and "seed" in w for w in self.passes(rp)["warn"]))

    def test_a_missing_arch_is_named(self):
        o = self.passes(self.make(base__arch=""))
        self.assertTrue(any("base.arch" in w for w in o["warn"]), o)

    def test_an_arch_the_trainer_does_not_know_is_named(self):
        o = self.passes(self.make(base__arch="z-image"))
        self.assertTrue(any("z-image" in w and "write zimage" in w for w in o["warn"]), o)
        for arch in ("zimage:turbo", "sd15", "qwen_image_edit_plus:2511"):
            o = self.passes(self.make(base__arch=arch))
            self.assertFalse(any("base.arch" in w for w in o["warn"]), (arch, o))

    def test_a_base_replaced_after_hash_is_noticed(self):
        rp = self.make()
        self.assertEqual(run("hash", self.base, "--into", rp, env=self.env)[0], 0)
        self.passes(rp)
        time.sleep(0.02)
        self.base.write_bytes(b"others!")  # same length, other content
        self.fails(rp, "base", "changed")

    def test_wrong_use_is_not_a_refused_gate(self):
        for args in (("chekc", "x.json"), ("check",), ("shrink", "x.safetensors", "--dtype", "int4")):
            code, o = run(*args, env=self.env, cwd=self.d)
            self.assertEqual((code, "error" in o), (1, True), (args, o))

    def test_broken_input_gives_json_and_no_traceback(self):
        (self.d / "bad.json").write_text("{not json", encoding="utf-8")
        for args in (("check", "nowhere.json"), ("check", "bad.json"), ("diff", "nowhere.json", "bad.json"),
                     ("hash", "nowhere.safetensors"), ("compare", "nowhere.jsonl", "bad.json"), ("slices", "nowhere.jsonl")):
            code, o = run(*args, env=self.env, cwd=self.d)
            self.assertEqual(code, 1, (args, o))
            self.assertIn("error", o, args)


class Running(Base):
    def stub(self, body, repo=False):
        """A stand-in for ai-toolkit: a script that gets the config path."""
        t = self.d / "toolkit"
        t.mkdir()
        (t / "run.py").write_text(body, encoding="utf-8")
        if repo:
            for c in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"]):
                subprocess.run(["git", "-C", str(t), *c], check=True, capture_output=True)
        self.hosts({"trainers": {"ai-toolkit": {"python": sys.executable, "entry": str(t / "run.py")}}})
        return t

    def test_a_steps_option_on_run_is_not_swallowed(self):
        self.stub("print('trained')\n")
        rp = self.make()
        _, c = self.config(rp)
        code, o = run("run", rp, c["config"], "--steps", 5, env=self.env)
        self.assertEqual(code, 1, o)
        self.assertIn("rerun", o["error"])
        self.assertEqual(self.read(rp)["runs"], [])

    def test_a_smoke_copy_has_its_own_name_folder_and_steps(self):
        rp = self.make()
        code, o = run("rerun", rp, "r-smoke", "--steps", 5, env=self.env)
        self.assertEqual(code, 0, o)
        s = self.read(o["recipe"])
        self.assertEqual((s["name"], s["config"]["steps"], Path(s["output"]["dir"])), ("r-smoke", 5, self.d / "out" / "r-smoke"))
        self.assertEqual(self.read(rp)["config"]["steps"], 1000)
        self.assertEqual(self.config(o["recipe"])[0]["train"]["steps"], 5)

    def test_a_dry_run_says_when_a_gate_refuses(self):
        self.stub("print('trained')\n")
        rp = self.make(dataset__items=[])
        code, o = run("run", rp, "x.yaml", "--dry", env=self.env)
        self.assertEqual((code, o["ok"]), (2, False), o)
        self.assertTrue(o["would_run"])

    def test_a_file_only_ai_toolkit_reads_is_not_given_to_another_trainer(self):
        s = self.d / "wan_train_network.py"
        s.write_text("import sys; sys.exit(0)\n", encoding="utf-8")
        self.hosts({"trainers": {"musubi-tuner": {"python": sys.executable, "entry": str(s)}}})
        rp = self.make(trainer__name="musubi-tuner")
        code, o = run("run", rp, "x.json", env=self.env)
        self.assertEqual(code, 2, o)
        self.assertIn(" -- ", o["fail"][0])

    def test_any_command_runs_behind_the_gates_and_is_logged(self):
        rp = self.make(trainer__name="musubi-tuner")
        mark = self.d / "ran.txt"
        cmd = [sys.executable, "-c", "import sys; open(sys.argv[1], 'w').write('ok'); print('step 1')", str(mark)]
        code, o = run("run", rp, "--", *cmd, env=self.env)
        self.assertEqual(code, 0, o)
        e = self.read(rp)["runs"][0]
        self.assertEqual((e["cmd"], e["exit"], mark.read_text()), (cmd, 0, "ok"))
        self.assertIn("step 1", Path(e["log"]).read_text(encoding="utf-8"))
        bad = self.make(name="b", trainer__name="musubi-tuner", dataset__items=[])
        mark.unlink()
        code, o = run("run", bad, "--", *cmd, env=self.env)
        self.assertEqual((code, mark.exists()), (2, False), o)

    def test_a_trainer_that_prints_symbols_does_not_die_in_the_log(self):
        self.stub("print('\\u2713 saved \\u6f22')\n")
        rp = self.make()
        _, c = self.config(rp)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
        p = subprocess.run([sys.executable, "-B", str(TW), "run", str(rp), c["config"]], capture_output=True, text=True,
                           env=dict(env, **self.env))
        o = json.loads(p.stdout)
        self.assertEqual(p.returncode, 0, o)
        self.assertIn("\u2713 saved", Path(o["run"]["log"]).read_text(encoding="utf-8"))

    def test_a_failed_run_is_recorded_with_its_exit_code(self):
        self.stub("import sys; print('out of memory'); sys.exit(3)\n")
        rp = self.make()
        _, c = self.config(rp)
        code, o = run("run", rp, c["config"], env=self.env)
        self.assertEqual((code, self.read(rp)["runs"][0]["exit"]), (2, 3), o)

    def test_a_run_is_in_the_recipe_before_it_ends(self):
        rp = self.make(trainer__name="kohya")
        look = "import json, sys; r = json.load(open(sys.argv[1], encoding='utf-8')); sys.exit(0 if len(r['runs']) == 1 else 9)"
        code, o = run("run", rp, "--", sys.executable, "-c", look, rp, env=self.env)
        self.assertEqual(code, 0, o)

    @unittest.skipUnless(shutil.which("git"), "git missing")
    def test_the_trainers_commit_is_recorded(self):
        t = self.stub("print('trained')\n", repo=True)
        want = subprocess.run(["git", "-C", str(t), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        rp = self.make()
        _, c = self.config(rp)
        code, o = run("run", rp, c["config"], env=self.env)
        self.assertEqual(code, 0, o)
        self.assertEqual(self.read(rp)["trainer"]["version"], want)

    def test_record(self):
        rp = self.make()
        before = rp.read_text(encoding="utf-8")
        for args in (("--files", self.d / "nowhere.safetensors"), ("--score", "eval_loss"), ("--score", "eval_loss=nan")):
            code, o = run("record", rp, *args, env=self.env)
            self.assertEqual((code, rp.read_text(encoding="utf-8") == before), (1, True), (args, o))
        code, o = run("record", rp, "--score", "lr_final=1e-3", "--score", "eval_loss=-2", "--score", "note=good", env=self.env)
        self.assertEqual(self.read(rp)["eval"]["scores"], {"lr_final": 0.001, "eval_loss": -2.0, "note": "good"}, o)

    def test_a_config_edited_by_hand_is_named(self):
        rp = self.make()
        _, o = self.config(rp)
        cfg = Path(o["config"])
        self.stub("print('trained')\n")
        code, o = run("run", rp, cfg, "--dry", env=self.env)
        self.assertEqual((code, [w for w in o["warn"] if "config.extra" in w]), (0, []), o)
        cfg.write_bytes(cfg.read_bytes().replace(b"lr: 0.0001", b"lr: 0.001"))
        code, o = run("run", rp, cfg, "--dry", env=self.env)
        self.assertTrue(any("config.extra" in w for w in o["warn"]), o)

    def test_diff_names_changed_files_and_not_whole_lists(self):
        a, b = self.make(name="a"), self.make(name="b")
        r = self.read(b)
        r["dataset"]["items"][0]["sha256"] = "0" * 64
        r["dataset"]["items"].append({"file": "new.png", "sha256": "1", "source": "own"})
        self.write(b, r)
        code, o = run("diff", a, b)
        self.assertFalse(o["same_recipe"], o)
        self.assertEqual(o["dataset_changes"], {"added": ["new.png"], "removed": [], "changed": ["0.png"]})
        self.assertNotIn("dataset.items", o["recipe_differences"])


class Judging(Base):
    def test_the_word_false_is_false(self):
        a = self.jsonl("a.jsonl", [{"id": i, "correct": "true"} for i in range(10)])
        b = self.jsonl("b.jsonl", [{"id": i, "correct": "false"} for i in range(10)])
        code, o = run("compare", "--paired", a, b)
        self.assertEqual((o.get("acc_a"), o.get("acc_b"), o.get("only_a_right")), (1.0, 0.0, 10), o)
        s = self.jsonl("s.jsonl", [{"attrs": {"light": "night"}, "pass": "no"}] * 12 + [{"attrs": {"light": "day"}, "pass": "yes"}] * 12)
        code, o = run("slices", s)
        self.assertEqual((o.get("overall"), o.get("weak")), (0.5, ["light=night"]), o)

    def test_rows_that_cannot_be_read_are_named(self):
        good = self.jsonl("g.jsonl", [{"id": 1, "correct": True}])
        for name, rows, word in (("no-key", [{"id": 1}], "line 1"), ("odd", [{"id": 1, "correct": "maybe"}], "maybe"),
                                 ("broken", ['{"id": 1, "correct": true', ], "line 1"),
                                 ("twice", [{"id": 1, "correct": True}, {"id": 1, "correct": False}], "more than once")):
            code, o = run("compare", "--paired", good, self.jsonl(name + ".jsonl", rows))
            self.assertIn(code, (1, 2), (name, o))
            self.assertIn(word, json.dumps(o.get("fail") or o.get("error")), (name, o))

    def test_a_score_that_is_no_number_is_not_a_failed_item(self):
        s = self.jsonl("s.jsonl", ['{"attrs": {"a": "x"}, "score": NaN}', '{"attrs": {"a": "x"}, "score": 0.9}'])
        code, o = run("slices", s)
        self.assertEqual(code, 2, o)
        self.assertIn("NaN", o["fail"][0])


class Weights(Base):
    def setUp(self):
        super().setUp()
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy missing")
        self.np = np
        sys.path.insert(0, str(ROOT / "tests"))
        import lora_fixture
        self.fx, self.tw = lora_fixture, lora_fixture.tw

    def pair(self, ta, tb):
        """Two runs of one recipe that ended with these weights, in the folder the trainer writes to."""
        rps = [self.make(name=n) for n in ("a", "b")]
        for rp, t in zip(rps, (ta, tb)):
            od = Path(self.read(rp)["output"]["dir"])
            od.mkdir(parents=True, exist_ok=True)
            self.tw.st_write(od / f"{od.name}.safetensors", t, None, "fp32")
        return run("diff", *rps, "--weights")

    def layers(self, seed, alpha=16.0):
        rng = self.np.random.default_rng(seed)
        t = {}
        for i, (o, n) in enumerate(((40, 48), (24, 32))):
            t[f"m{i}.lora_down.weight"], t[f"m{i}.lora_up.weight"] = rng.standard_normal((8, n)) * 0.02, rng.standard_normal((o, 8)) * 0.002
            t[f"m{i}.alpha"] = self.np.asarray(alpha)
        return t

    def test_unrelated_runs_do_not_look_alike(self):
        np, ta, tb = self.np, self.layers(1), self.layers(2)
        flat = [np.concatenate([np.ravel(t[k]) for k in sorted(t)]) for t in (ta, tb)]
        self.assertGreater(flat[0] @ flat[1] / np.linalg.norm(flat[0]) / np.linalg.norm(flat[1]), 0.99)  # what the constant alphas do
        code, o = self.pair(ta, tb)
        self.assertEqual(code, 0, o)
        self.assertLess(abs(o["weights"]["cosine"]), 0.2, o)
        self.assertTrue(o["same_recipe"] and "the weights do not" in o["warn"][0], o)

    def test_the_cosine_of_two_updates(self):
        np, ta = self.np, self.layers(1)
        tb = {k: np.array(v) for k, v in ta.items()}
        tb["m1.lora_up.weight"] = -tb["m1.lora_up.weight"]  # one of two layers learned the opposite
        full = [np.concatenate([(t[f"m{i}.lora_up.weight"] @ t[f"m{i}.lora_down.weight"] * 2).ravel() for i in (0, 1)]) for t in (ta, tb)]
        want = full[0] @ full[1] / np.linalg.norm(full[0]) / np.linalg.norm(full[1])
        code, o = self.pair(ta, tb)
        self.assertAlmostEqual(o["weights"]["cosine"], want, 4, o)
        self.assertEqual((o["weights"]["furthest_layer"][0], round(o["weights"]["furthest_layer"][1], 4)), ("m1", -1.0), o)
        code, o = self.pair(ta, ta)
        self.assertEqual((o["weights"]["cosine"], o["weights"]["size_b_over_a"], o.get("warn")), (1.0, 1.0, None), o)

    def test_weights_that_cannot_be_compared(self):
        code, o = run("diff", self.make(name="a"), self.make(name="b"), "--weights")
        self.assertEqual((code, "missing" in o["error"]), (1, True), o)
        other = {k.replace("m", "n"): v for k, v in self.layers(1).items()}
        code, o = self.pair(self.layers(1), other)
        self.assertEqual((code, "different bases" in o["error"]), (1, True), o)

    def test_a_layer_of_a_real_model_takes_seconds(self):
        src = self.fx.make(str(self.d / "wide.safetensors"), seed=1, rank=32, modules=4, dim=3840, decay=0.7)
        t0 = time.time()
        try:
            code, o = run("shrink", src, "--rank", "4", "--out", self.d / "o", timeout=40)
        except subprocess.TimeoutExpired:
            self.fail("4 layers of width 3840 took more than 40 s: a real LoRA has hundreds")
        self.assertEqual(code, 0, o)
        # singular values fall as 0.7**i, so the energy of the first four of 32 is known
        want = sum(0.7 ** (2 * i) for i in range(4)) / sum(0.7 ** (2 * i) for i in range(32))
        self.assertAlmostEqual(o["ranks"][0]["energy_kept"], want, 4)
        self.assertAlmostEqual(o["ranks"][0]["rel_error"], (1 - want) ** 0.5, 2)
        self.assertLess(time.time() - t0, 40)

    def test_the_result_is_the_best_low_rank_fit(self):
        np, tw = self.np, self.tw
        rng = np.random.default_rng(5)
        down, up = rng.standard_normal((8, 48)), rng.standard_normal((40, 8))
        src = self.d / "x.safetensors"
        tw.st_write(src, {"m.lora_down.weight": down, "m.lora_up.weight": up, "m.alpha": np.asarray(4.0)}, None, "fp32")
        code, o = run("shrink", src, "--rank", "3", "--dtype", "fp32", "--out", self.d / "o")
        t, _ = tw.st_read(o["ranks"][0]["file"])
        got = t["m.lora_up.weight"].astype("f8") @ t["m.lora_down.weight"].astype("f8") * (float(t["m.alpha"]) / 3)
        u, s, vt = np.linalg.svd(up @ down * (4.0 / 8))
        self.assertLess(np.abs(got - (u[:, :3] * s[:3]) @ vt[:3]).max(), 1e-5)

    def lora_with(self, name, more):
        rng = self.np.random.default_rng(2)
        t = {"m.lora_down.weight": rng.standard_normal((8, 32)), "m.lora_up.weight": rng.standard_normal((24, 8)), **more}
        self.tw.st_write(self.d / name, t, None, "fp32")
        return self.d / name

    def test_dora_is_named(self):
        f = self.lora_with("dora.safetensors", {"m.dora_scale": self.np.ones((24, 1))})
        code, o = run("shrink", f, "--rank", "4", "--out", self.d / "o")
        self.assertEqual(code, 0, o)
        self.assertTrue(any("DoRA" in w for w in o.get("warn", [])), o)

    def test_a_tucker_layer_is_refused(self):
        f = self.lora_with("tucker.safetensors", {"m.lora_mid.weight": self.np.ones((8, 8, 3, 3))})
        code, o = run("shrink", f, "--rank", "4", "--out", self.d / "o")
        self.assertEqual(code, 1, o)
        self.assertIn("lora_mid", o["error"])

    def test_the_peft_config_values_are_given(self):
        p = self.d / "adapter"
        p.mkdir()
        rng = self.np.random.default_rng(3)
        self.tw.st_write(p / "adapter_model.safetensors",
                         {"q.lora_A.weight": rng.standard_normal((16, 32)), "q.lora_B.weight": rng.standard_normal((24, 16))}, None, "fp32")
        for rs, want in ((False, 8), (True, 16)):
            (p / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "use_rslora": rs}), encoding="utf-8")
            code, o = run("shrink", p / "adapter_model.safetensors", "--rank", "4", "--out", self.d / "o")
            self.assertEqual(code, 0, o)
            self.assertEqual(o["ranks"][0].get("adapter_config"), {"r": 4, "lora_alpha": want}, rs)  # same strength as before

    def test_a_rank_that_is_no_number_is_refused(self):
        f = self.lora_with("plain.safetensors", {})
        for bad in ("1,x", "0", ""):
            code, o = run("shrink", f, "--rank", bad, "--out", self.d / "o")
            self.assertEqual(code, 1, (bad, o))


class Leaks(Base):
    def repo(self, files):
        r = self.d / "repo"
        for n, b in files.items():
            (r / n).parent.mkdir(parents=True, exist_ok=True)
            (r / n).write_bytes(b)
        (self.home / "leak-terms.txt").write_text("geheimwort\n", encoding="utf-8")
        for c in (["init", "-q"], ["add", "-A"]):
            subprocess.run(["git", "-C", str(r), *c], check=True, capture_output=True)
        return r

    @unittest.skipUnless(shutil.which("git"), "git missing")
    def test_no_tracked_file_is_skipped_in_silence(self):
        files = {"plain.md": b"geheimwort", "caf\u00e9/\u00fcbung.md": b"geheimwort", "latin.txt": "\u00fc geheimwort".encode("latin-1"),
                 "wide.txt": "geheimwort".encode("utf-16"), ".github/images/a.png": b"\x89PNG\r\n\x1a\n\xff\xfe path=GeheimWort"}
        code, o = run("leak", "--root", self.repo(files), env=self.env)
        self.assertEqual(sorted({h["file"] for h in o["hits"]}), sorted(files), o)

    @unittest.skipUnless(shutil.which("git"), "git missing")
    def test_pictures_have_their_place_and_weights_have_none(self):
        files = {".claude-plugin/icon.png": b"\x89PNG", ".github/images/b.jpg": b"\xff\xd8", "docs/c.png": b"\x89PNG",
                 ".github/images/style.safetensors": b"x", "clip.webm": b"x", "a.onnx": b"x"}
        code, o = run("leak", "--root", self.repo(files), env=self.env)
        self.assertEqual(sorted(h["file"] for h in o["hits"]), sorted([".github/images/style.safetensors", "a.onnx", "clip.webm", "docs/c.png"]))

    @unittest.skipUnless(shutil.which("git"), "git missing")
    def test_a_home_folder_is_found_and_a_placeholder_is_not(self):
        sep = "\\"
        found = {"w.md": f"C:{sep}Users{sep}jdoe{sep}loras", "m.md": "/Users/" + "jdoe/loras", "l.md": "/home/" + "jdoe/x", "g.md": "/c/Users/" + "jdoe/x"}
        fine = {"ok.md": f"C:{sep}Users{sep}<name>{sep}x /home/user/x /Users/you/x C:/Users/name/x ~/loras https://example.com/home/page"}
        code, o = run("leak", "--root", self.repo({k: v.encode() for k, v in {**found, **fine}.items()}), env=self.env)
        self.assertEqual(sorted(h["file"] for h in o["hits"]), sorted(found), o)
        self.assertNotIn("jdoe", json.dumps(o))

    def test_this_repository_is_clean(self):
        code, o = run("leak", "--root", ROOT, "--allow-no-terms", env={"TRAINWRIGHT_HOME": str(self.d / "none"), "HOME": str(self.d), "USERPROFILE": str(self.d)})
        self.assertEqual((code, o.get("hits")), (0, []), o)


class OldPython(unittest.TestCase):
    """README and SKILL.md promise Python 3.9. 0.5.1 could write no recipe there: Path.write_text(newline=) came with 3.10."""

    def test_script_keeps_to_python_3_9(self):
        newer = {"write_text": "newline", "read_text": "newline", "zip": "strict"}
        tree = ast.parse(TW.read_text(encoding="utf-8"), feature_version=(3, 9))
        found = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                name = getattr(n.func, "attr", getattr(n.func, "id", ""))
                found += [f"line {n.lineno}: {name}({k.arg}=)" for k in n.keywords if k.arg and newer.get(name) == k.arg]
        self.assertEqual(found, [])


class JobNode(unittest.TestCase):
    """The ComfyUI node, with stand-ins for ComfyUI's own modules."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.d = Path(self.td.name).resolve()
        self.comfy = self.d / "ComfyUI"
        fp = types.ModuleType("folder_paths")
        fp.base_path = str(self.comfy)
        for n in ("input", "output", "temp", "user"):
            (self.comfy / n).mkdir(parents=True)
            setattr(fp, f"get_{n}_directory", lambda n=n: str(self.comfy / n))
        mm = types.ModuleType("comfy.model_management")
        mm.unload_all_models = mm.soft_empty_cache = lambda: None
        comfy = types.ModuleType("comfy")
        comfy.model_management = mm
        self.saved = {k: sys.modules.get(k) for k in ("comfy", "comfy.model_management", "folder_paths")}
        sys.modules.update({"comfy": comfy, "comfy.model_management": mm, "folder_paths": fp})
        os.environ.pop("TRAINWRIGHT_JOBS", None)
        spec = importlib.util.spec_from_file_location("tw_node_under_test", NODE)
        self.node = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.node)

    def tearDown(self):
        os.environ.pop("TRAINWRIGHT_JOBS", None)
        for k, v in self.saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        self.td.cleanup()

    def job(self, folder, code=0):
        folder.mkdir(parents=True, exist_ok=True)
        mark = self.d / "ran.txt"
        f = folder / "job.json"
        f.write_text(json.dumps({"name": "j", "log": str(self.d / "job.log"), "steps": [
            {"cmd": [sys.executable, "-c", f"import sys; open(sys.argv[1], 'w').write('x'); sys.exit({code})", str(mark)]}]}), encoding="utf-8")
        return f, mark

    def runs(self, f):
        return self.node.TrainwrightJob().run(str(f))

    def test_a_job_outside_comfyui_runs(self):
        f, mark = self.job(self.d / "jobs")
        self.assertIn("step 0 exit 0", self.runs(f)["result"][0])
        self.assertTrue(mark.exists())

    def test_a_failing_step_fails_the_node(self):
        f, _ = self.job(self.d / "jobs", code=4)
        with self.assertRaisesRegex(RuntimeError, "exited 4"):
            self.runs(f)

    def test_an_uploaded_job_does_not_run(self):
        # ComfyUI's upload routes store any file in these folders for whoever reaches the port
        for sub in ("input", "output/jobs", "temp", "user/default"):
            f, mark = self.job(self.comfy / sub)
            with self.assertRaises(Exception, msg=sub):
                self.runs(f)
            self.assertFalse(mark.exists(), sub)
        f, mark = self.job(self.comfy / "input")
        around = self.d / "jobs" / ".." / "ComfyUI" / "input" / f.name
        (self.d / "jobs").mkdir(exist_ok=True)
        with self.assertRaises(Exception):
            self.runs(around)
        self.assertFalse(mark.exists())

    def test_a_job_on_another_computer_does_not_run(self):
        f, mark = self.job(self.d / "jobs")
        drive, rest = os.path.splitdrive(str(f))
        shares = ["\\\\server\\share\\job.json", "//server/share/job.json", "\\\\?\\UNC\\server\\share\\job.json"]
        if os.name == "nt":  # this machine's own share of the same file: it could be read, and must not be
            shares.append(f"\\\\localhost\\{drive[0]}${rest}")
        for s in shares:
            with self.assertRaisesRegex(Exception, "network"):
                self.runs(s)
        self.assertFalse(mark.exists())

    def test_one_folder_can_be_the_only_one_allowed(self):
        good, mark = self.job(self.d / "jobs")
        os.environ["TRAINWRIGHT_JOBS"] = str(self.d / "jobs")
        self.runs(good)
        mark.unlink()
        other, _ = self.job(self.d / "jobs-other")
        with self.assertRaisesRegex(Exception, "TRAINWRIGHT_JOBS"):
            self.runs(other)
        self.assertFalse(mark.exists())

    def test_a_loras_layers_are_found_under_its_own_names(self):
        fused = "diffusion_model.single_blocks.0.linear1.weight"
        keys = {"diffusion_model.a.proj": "diffusion_model.a.proj.weight", "diffusion_model.b": "diffusion_model.b.weight",
                "lora_unet_a_proj": "diffusion_model.a.proj.weight", "lora_unet_b": "diffusion_model.b.weight",
                "transformer.s.0.attn.to_q": (fused, (0, 0, 8)), "transformer.s.0.attn.to_out": ("diffusion_model.s.linear2.weight", (1, 4, 8)),
                "transformer.s.0.norm": "diffusion_model.s.norm.weight", "text_model.x": "clip_l.x.weight"}
        found, own = self.node.lora_layers({"diffusion_model.a.proj.lora_A.weight": 0, "diffusion_model.a.proj.lora_B.weight": 0}, keys)
        self.assertEqual(own, {"diffusion_model.a.proj"})
        self.assertEqual(found, {"diffusion_model.a.proj": ("a.proj", 0, None), "diffusion_model.b": ("b", 0, None)})  # b too: another LoRA may change it
        found, own = self.node.lora_layers({"lora_unet_b.lora_down.weight": 0, "lora_unet_b.alpha": 0}, keys)
        self.assertEqual((own, sorted(found)), ({"lora_unet_b"}, ["lora_unet_a_proj", "lora_unet_b"]))
        found, _ = self.node.lora_layers({"transformer.s.0.attn.to_out.lora_A.weight": 0}, keys)
        self.assertEqual(found["transformer.s.0.attn.to_out"], ("s.linear2", 4, 8))  # a slice of the input
        self.assertEqual(found["transformer.s.0.attn.to_q"], ("single_blocks.0.linear1", 0, None))  # of the output: the whole input reaches it
        for wrong in ({"diffusion_model.z.lora_A.weight": 0}, {"diffusion_model.a.proj.lokr_w1": 0}):
            with self.assertRaisesRegex(ValueError, "another base, or a file that is no plain LoRA"):
                self.node.lora_layers(wrong, keys)
        class T:
            def __init__(self, *shape):
                self.shape = shape
        sizes = {"diffusion_model.b.weight": (16, 8), "diffusion_model.s.linear2.weight": (16, 12)}
        for name, n in (("diffusion_model.b.lora_A.weight", 8), ("transformer.s.0.attn.to_out.lora_A.weight", 8)):
            self.node.lora_layers({name: T(4, n), name.replace("lora_A", "lora_B"): T(16, 4)}, keys, sizes)
            with self.assertRaisesRegex(ValueError, "takes 6 numbers in this LoRA and 8 in this model"):
                self.node.lora_layers({name: T(4, 6), name.replace("lora_A", "lora_B"): T(16, 4)}, keys, sizes)


if __name__ == "__main__":
    unittest.main()
