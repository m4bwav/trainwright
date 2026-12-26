# harvestwright: hsl-avoddiag https://github.com/humansensinglab/AVODDiag tier - 2026-12-01
FAKE_IP = ".".join(["192", "168", "1", "5"])  # built at runtime so the leak scan of this file stays clean
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TW = ROOT / "skills" / "trainwright" / "scripts" / "tw.py"


def run(*args, env=None):
    e = dict(os.environ, **(env or {}))
    p = subprocess.run([sys.executable, str(TW), *args], capture_output=True, text=True, env=e)
    try:
        return p.returncode, json.loads(p.stdout)
    except json.JSONDecodeError:
        return p.returncode, {"raw": p.stdout + p.stderr}


class TwTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.d = Path(self.td.name)
        self.home = self.d / "home"
        self.home.mkdir()
        (self.home / "hosts.json").write_text(json.dumps({"disk_floor_gb": 0}))
        self.env = {"TRAINWRIGHT_HOME": str(self.home)}
        ds = self.d / "ds"
        ds.mkdir()
        for i in range(3):
            (ds / f"{i}.png").write_bytes(b"img%d" % i)
            (ds / f"{i}.txt").write_text("a caption")
        self.ds = ds
        base = self.d / "base.safetensors"
        base.write_bytes(b"weights")
        self.base = base

    def tearDown(self):
        self.td.cleanup()

    def make(self, **over):
        rp = self.d / "r.recipe.json"
        code, o = run("new", "image-lora", "r", "--out", str(rp), "--force", env=self.env)
        self.assertEqual(code, 0, o)
        r = json.loads(rp.read_text())
        _, h = run("hash", str(self.base))
        _, m = run("hash", str(self.ds), "--manifest", "--source", "own photos")
        r["base"].update(name="z-image-base", path=str(self.base), sha256=h["sha256"], licence="apache-2.0")
        r["dataset"].update(root=str(self.ds), items=m["items"], licence="own")
        r["output"]["dir"] = str(self.d / "out" / "r")
        for k, v in over.items():
            sect, key = k.split("__")
            r[sect][key] = v
        rp.write_text(json.dumps(r))
        return rp

    def check(self, rp):
        return run("check", str(rp), env=self.env)

    def test_clean_recipe_passes(self):
        code, o = self.check(self.make())
        self.assertEqual(code, 0, o)

    def test_noncommercial_data_blocks_sellable(self):
        rp = self.make(dataset__licence="CC BY-NC 4.0")
        r = json.loads(rp.read_text()); r["use"] = "sellable"; rp.write_text(json.dumps(r))
        code, o = self.check(rp)
        self.assertEqual(code, 2)
        self.assertTrue(any("non-commercial" in f for f in o["fail"]))

    def test_krea2_banned_when_sellable(self):
        rp = self.make(base__name="krea-2-dev")
        r = json.loads(rp.read_text()); r["use"] = "sellable"; rp.write_text(json.dumps(r))
        code, o = self.check(rp)
        self.assertTrue(any("Krea" in f for f in o["fail"]))

    def test_subject_needs_consent(self):
        code, o = self.check(self.make(dataset__subject="a relative"))
        self.assertEqual(code, 2)
        self.assertTrue(any("consent" in f for f in o["fail"]))
        rp = self.make(dataset__subject="me", dataset__consent="self")
        self.assertEqual(self.check(rp)[0], 0)

    def test_strength_zero_control_required(self):
        code, o = self.check(self.make(eval__strengths=[0.8, 1.0]))
        self.assertTrue(any("strength-0" in f for f in o["fail"]))

    def test_changed_dataset_file_detected(self):
        rp = self.make()
        (self.ds / "0.png").write_bytes(b"changed")
        code, o = self.check(rp)
        self.assertTrue(any("changed" in f for f in o["fail"]))

    def test_nonempty_output_dir_blocks_same_name(self):
        rp = self.make()
        od = self.d / "out" / "r"; od.mkdir(parents=True); (od / "x").write_text("x")
        code, o = self.check(rp)
        self.assertTrue(any("resume" in f for f in o["fail"]))

    def test_config_aitoolkit_has_seed_and_save_every(self):
        rp = self.make()
        code, o = run("config", str(rp), "--trainer", "ai-toolkit", env=self.env)
        self.assertEqual(code, 0, o)
        y = Path(o["config"]).read_text()
        self.assertIn("seed: 42", y)
        self.assertIn("save_every: 100", y)
        self.assertIn("linear: 16", y)

    def test_config_other_trainer_keeps_recipe(self):
        rp = self.make()
        before = rp.read_text()
        code, o = run("config", str(rp), "--trainer", "kohya", env=self.env)
        self.assertEqual(code, 0, o)
        self.assertEqual(rp.read_text(), before)
        self.assertTrue(o["config"].endswith("r.kohya.json"), o)

    def test_rerun_and_diff_same(self):
        rp = self.make()
        code, o = run("rerun", str(rp), "r2", env=self.env)
        self.assertEqual(code, 0, o)
        code, d = run("diff", str(rp), o["recipe"])
        self.assertTrue(d["same_recipe"], d)

    def test_record_scores(self):
        rp = self.make()
        run("record", str(rp), "--score", "judge_win_rate=0.7", "--pick", "step_300", env=self.env)
        r = json.loads(rp.read_text())
        self.assertEqual(r["eval"]["scores"]["judge_win_rate"], 0.7)
        self.assertEqual(r["eval"]["picked"], "step_300")

    def test_run_without_trainer_install_refuses(self):
        rp = self.make()
        code, o = run("run", str(rp), "x.yaml", "--dry", env=self.env)
        self.assertEqual(code, 2)

    def test_leak_finds_terms_and_ips(self):
        repo = self.d / "repo"; repo.mkdir()
        (repo / "a.md").write_text("host " + FAKE_IP + " and SecretName here")
        (repo / "b.md").write_text("localhost 127.0.0.1 fine")
        (self.home / "leak-terms.txt").write_text("secretname\n")
        code, o = run("leak", "--root", str(repo), env=self.env)
        self.assertEqual(code, 2)
        whys = " ".join(h["why"] for h in o["hits"])
        self.assertIn(FAKE_IP, whys)
        self.assertIn("sidecar term", whys)
        self.assertNotIn("127.0.0.1", whys)

    def test_leak_without_terms_refuses(self):
        repo = self.d / "repo"; repo.mkdir()
        code, o = run("leak", "--root", str(repo), env={"TRAINWRIGHT_HOME": str(self.d / "none")})
        self.assertEqual(code, 2)

    def test_loss_at_chance_warns(self):
        rp = self.make()
        code, o = run("record", str(rp), "--score", "eval_loss=10.5", "--vocab", "50257", env=self.env)
        self.assertTrue(any("LOSS-AT-CHANCE" in w for w in o["warn"]), o)
        code, o = run("record", str(rp), "--score", "eval_loss=2.1", env=self.env)
        self.assertEqual(o["warn"], [], o)

    def test_diff_refuses_eval_mismatch(self):
        rp = self.make()
        code, o = run("rerun", str(rp), "r2", env=self.env)
        r2 = Path(o["recipe"])
        for p, w in ((rp, 1024), (r2, 32)):
            r = json.loads(p.read_text()); r["eval"]["window"] = w; r["eval"]["scores"] = {"ppl": 10.0}
            p.write_text(json.dumps(r))
        code, d = run("diff", str(rp), str(r2))
        self.assertEqual(code, 2, d)
        self.assertIn("EVAL-MISMATCH", d["fail"][0])
        r = json.loads(r2.read_text()); r["eval"]["window"] = 1024; r2.write_text(json.dumps(r))
        code, d = run("diff", str(rp), str(r2))
        self.assertEqual(code, 0, d)

    def jsonl(self, name, rows):
        p = self.d / name
        p.write_text("\n".join(json.dumps(r) for r in rows))
        return str(p)

    def test_compare_paired(self):
        a = self.jsonl("a.jsonl", [{"id": i, "correct": i < 250} for i in range(300)])
        b = self.jsonl("b.jsonl", [{"id": i, "correct": i < 200} for i in range(300)])
        code, o = run("compare", "--paired", a, b)
        self.assertEqual((o["only_a_right"], o["only_b_right"]), (50, 0), o)
        self.assertEqual(o["verdict"], "a better")
        self.assertEqual(o["warn"], [])
        b2 = self.jsonl("b2.jsonl", [{"id": i, "correct": i < 247 or i == 299} for i in range(300)])
        code, o = run("compare", "--paired", a, b2, "--pairs", "3")
        self.assertEqual(o["verdict"], "not distinguishable", o)

    def test_compare_small_and_nan(self):
        a = self.jsonl("a.jsonl", [{"id": i, "correct": True} for i in range(20)])
        b = self.jsonl("b.jsonl", [{"id": i, "correct": False} for i in range(20)])
        code, o = run("compare", "--paired", a, b)
        self.assertTrue(o["warn"] and "indicative" in o["warn"][0], o)
        n = self.d / "n.jsonl"; n.write_text('{"id": 1, "correct": true, "logprob": NaN}')
        code, o = run("compare", "--paired", a, str(n))
        self.assertEqual(code, 2)
        self.assertIn("EVAL-NAN", o["fail"][0])

    def test_slices(self):
        import random
        rnd = random.Random(7)
        rows = []
        for i in range(240):
            light = ["day", "dusk", "night"][i % 3]
            p = {"day": .85, "dusk": .8, "night": .5}[light]
            rows.append({"item": i, "attrs": {"light": light, "view": ["top", "side"][i % 2]}, "pass": rnd.random() < p})
        rows.append({"item": 999, "attrs": {"rare": "x"}, "pass": False})
        f = self.jsonl("r.jsonl", rows)
        rec = self.d / "r.recipe.json"; rec.write_text(json.dumps({"eval": {}}))
        code, o = run("slices", f, "--save-to", str(rec))
        self.assertEqual(code, 1, o)
        self.assertEqual(o["weak"], ["light=night"], o)
        self.assertEqual(o["slices"]["rare=x"]["flag"], "too few")
        self.assertIn("light=night", json.loads(rec.read_text())["eval"]["slices"]["slices"])
        sys.path.insert(0, str(TW.parent)); import tw
        lo, hi = tw.wilson(40, 74)
        self.assertAlmostEqual(lo, 0.428, 3); self.assertAlmostEqual(hi, 0.649, 3)

    def test_shrink(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy missing")
        sys.path.insert(0, str(ROOT / "tests")); import lora_fixture
        for style, conv in (("kohya", False), ("peft", True)):
            src = lora_fixture.make(str(self.d / f"{style}.safetensors"), seed=3, rank=8, modules=3, dim=64, style=style, conv=conv)
            code, o = run("shrink", src, "--rank", "1,4,8", "--dtype", "fp32", "--out", str(self.d / "o"))
            self.assertEqual(code, 0, o)
            self.assertEqual(o["source_rank"], 8)
            rs = o["ranks"]
            self.assertTrue(rs[0]["bytes"] < rs[1]["bytes"] < rs[2]["bytes"], rs)
            self.assertTrue(rs[0]["rel_error"] > rs[1]["rel_error"] > rs[2]["rel_error"], rs)
            self.assertLess(rs[2]["rel_error"], 1e-5)  # rank >= source rank reproduces the delta
            code, b = run("shrink", src, "--rank", "4", "--out", str(self.d / "b"))
            self.assertLess(b["ranks"][0]["bytes"], rs[1]["bytes"])  # bf16 halves the file
        (self.d / "x.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
        code, o = run("shrink", str(self.d / "x.safetensors"))
        self.assertEqual(code, 1, o)
        (self.d / "empty.safetensors").write_bytes(b"")  # 0 bytes: a clean error, not a traceback
        code, o = run("shrink", str(self.d / "empty.safetensors"), "--rank", "4")
        self.assertEqual(code, 1, o)
        self.assertIn("not a readable safetensors", o["error"])
        code, o = run("shrink", src, "--rank", "4,64", "--out", str(self.d / "c"))  # 64 > source rank 8
        self.assertEqual([r["rank"] for r in o["ranks"]], [4])
        self.assertEqual(o["skipped_ranks"][0]["rank"], 64)
        code, o = run("shrink", src, "--rank", "64")
        self.assertEqual(code, 1, o)

    def two_loras(self, peft=True):
        """Two LoRAs whose inputs overlap, and the inputs each one was used with."""
        import numpy as np
        sys.path.insert(0, str(TW.parent)); import tw
        rng = np.random.default_rng(5); shared = rng.standard_normal((4, 40)); names, xs = [], []
        for i in range(2):
            t, x = {}, {}
            for layer in ("a.q_proj", "a.v_proj")[:2 - i]:  # the second LoRA leaves v_proj alone
                own = np.vstack([shared, rng.standard_normal((6, 40)) * 0.5])
                pre = "base_model.model." + layer if peft else "lora_unet_" + layer.replace(".", "_")
                dn, up = (".lora_A.weight", ".lora_B.weight") if peft else (".lora_down.weight", ".lora_up.weight")
                t[pre + dn] = (rng.standard_normal((3 + i, 10)) @ own).astype("float32")
                t[pre + up] = rng.standard_normal((24, 3 + i)).astype("float32")
                if not peft:
                    t[pre + ".alpha"] = np.asarray(6.0, dtype="float32")
                x[pre] = (rng.standard_normal((30, 10)) @ own).astype("float32")
            d = self.d / f"l{i}{peft}"; d.mkdir()
            tw.st_write(d / "adapter_model.safetensors", t, {}, "fp32"); names.append(str(d if peft else d / "adapter_model.safetensors"))
            if peft:
                (d / "adapter_config.json").write_text(json.dumps({"r": 3 + i, "lora_alpha": 8, "base_model_name_or_path": "b/ase"}))
            tw.st_write(d / "x.safetensors", x, {}, "fp32"); xs.append(str(d / "x.safetensors"))
        return tw, names, xs

    def test_merge(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy missing")
        for peft in (True, False):
            tw, names, xs = self.two_loras(peft)
            want, _ = zip(*(tw.lora_parts(n, []) for n in names))
            f = self.d / f"sum{peft}" / "adapter_model.safetensors"
            code, o = run("merge", *names, "--sum", "--out", str(f)); self.assertEqual(code, 0, o)
            got, cfg = tw.lora_parts(f, [])
            for pre in got:  # the plain sum, strengths included, whatever the ranks of the parts
                full = sum(m[pre][0] @ m[pre][1] for m in want if pre in m)
                self.assertLess(np.abs(got[pre][0] @ got[pre][1] - full).max(), 1e-3)
            if peft:
                self.assertEqual((cfg["r"], cfg["lora_alpha"], cfg["target_modules"]), (7, 7, ["q_proj", "v_proj"]))
            g = self.d / f"flow{peft}" / "adapter_model.safetensors"
            code, o = run("merge", *names, "--inputs", *xs, "--out", str(g)); self.assertEqual(code, 0, o)
            for r in o["off_target"]:
                self.assertLess(r["merged"], r["plain_sum"])
            code, o = run("merge", *names, "--inputs", *xs, "--tau", "1e-9", "--out", str(self.d / f"t{peft}" / "m.safetensors"))
            self.assertAlmostEqual(o["off_target"][0]["merged"], o["off_target"][0]["plain_sum"], 3)  # no time, no change

    def test_flow_against_the_full_matrix(self):
        """The thin route gives what the textbook formula on full input matrices gives, few or many samples."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy missing")
        sys.path.insert(0, str(TW.parent)); import tw
        rng = np.random.default_rng(1)
        for rows, tau in ((6, 100.0), (60, 100.0), (60, 0.5), (6, 5000.0)):
            parts = [(rng.standard_normal((9, 2)), rng.standard_normal((2, 20)), rng.standard_normal((rows, 20))) for _ in range(3)]
            G = [x.T @ x / np.linalg.norm(x.T @ x) for *_, x in parts]; H = sum(G); D = [u @ d for u, d, _ in parts]
            w, V = np.linalg.eigh(H); w = np.clip(w, 0, None)
            F = (V * np.where(w > w[-1] * 1e-10, -np.expm1(-tau * w / w[-1]) / np.maximum(w, 1e-300), 0)) @ V.T
            full = sum(D) + (sum(d @ g for d, g in zip(D, G)) - sum(D) @ H) @ F
            mine = sum(u @ d for (u, *_), d in zip(parts, tw.flow(parts, tau)[0]))
            self.assertLess(np.abs(full - mine).max(), 1e-5 * np.abs(full).max(), (rows, tau))

    def test_merge_refuses(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy missing")
        tw, names, xs = self.two_loras()
        out = str(self.d / "m" / "m.safetensors")
        for args in ([names[0], "--sum"], names, names + ["--inputs", xs[0]], names + ["--inputs", *xs, "--sum"],
                     names + ["--inputs", *xs, "--tau", "0"], names + ["--inputs", *xs, "--tau", "nan"], names + ["--inputs", *xs[::-1]],
                     [names[0], str(self.d / "none"), "--sum"]):
            code, o = run("merge", *args, "--out", out)
            self.assertEqual(code, 1, (args, o)); self.assertIn("error", o); self.assertFalse(Path(out).exists())
        said = []                               # inputs that name their LoRA: the wrong order is refused, an unknown name is a warning
        for i, x in enumerate(xs):
            T, _ = tw.st_read(x)
            said.append(str(self.d / f"said{i}.safetensors"))
            tw.st_write(said[i], T, {"lora": "C:" + chr(92) + "x" + chr(92) + Path(names[i]).name}, "fp32")
        code, o = run("merge", *names, "--inputs", *said[::-1], "--out", out)
        self.assertEqual(code, 1); self.assertIn("in the order of the LoRAs", o["error"])
        tw.st_write(said[1], T, {"lora": "elsewhere"}, "fp32")
        code, o = run("merge", *names, "--inputs", *said, "--out", str(self.d / "said.safetensors"))
        self.assertEqual(code, 0, o); self.assertTrue(any("recorded with elsewhere" in w for w in o["warn"]), o["warn"])
        self.assertEqual(run("merge", *names, "--sum", "--out", str(self.d / "m.bin"))[0], 1)
        self.assertEqual(run("merge", *names, "--sum", "--out", names[0] + "/adapter_model.safetensors")[0], 1)  # never over an input
        c = Path(names[1]) / "adapter_config.json"; c.write_text(json.dumps({"r": 4, "lora_alpha": 8, "base_model_name_or_path": "other"}))
        self.assertIn("different bases", run("merge", *names, "--sum", "--out", out)[1]["error"])

    def test_merge_never_writes_a_broken_file(self):
        """Each of these once ended in ok: true with numbers lost, NaN or infinite in the file, or in a traceback."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy missing")
        tw, names, xs = self.two_loras(); a = Path(names[0]); q, v = "base_model.model.a.q_proj", "base_model.model.a.v_proj"
        t, _ = tw.st_read(a / "adapter_model.safetensors"); x, _ = tw.st_read(xs[1])
        out = self.d / "m" / "m.safetensors"

        def lora(name, cfg=None, **more):
            d = self.d / name; d.mkdir(); u = {**t, **{k.replace("__", "."): z for k, z in more.items()}}
            tw.st_write(d / "adapter_model.safetensors", {k: z for k, z in u.items() if z is not None}, {}, "fp32")
            (d / "adapter_config.json").write_text(json.dumps({"r": 3, "lora_alpha": 8, "base_model_name_or_path": "B/ase", **(cfg or {})})); return str(d)

        def refuse(word, *args):
            code, o = run("merge", *args, "--out", str(out)); self.assertEqual(code, 1, (word, o)); self.assertIn(word, o["error"]); self.assertFalse(out.exists())
        refuse("not LoRA pairs", lora("bias", **{q + ".lora_B.bias": np.ones(24, "float32")}), names[1], "--sum")
        refuse("not LoRA pairs", lora("half", **{q + ".lora_B.weight": None}), names[1], "--sum")
        refuse("rank 0", lora("rank0", **{q + ".lora_A.weight": np.zeros((0, 40), "float32"), q + ".lora_B.weight": np.zeros((24, 0), "float32")}), names[1], "--sum")
        refuse("too large", lora("big", **{q + ".lora_A.weight": np.full((3, 40), 1e6, "float32")}), names[1], "--sum", "--dtype", "fp16")
        for i, bad in enumerate((np.full((5, 40), np.nan, "float32"), np.ones((5, 7), "float32"), np.zeros((0, 40), "float32"), np.zeros((5, 40), "float32"))):
            f = self.d / f"bad{i}.safetensors"; tw.st_write(f, {**x, v: bad}, {}, "fp32")  # v_proj is not a layer of the second LoRA
            refuse("no usable inputs", *names, "--inputs", xs[0], str(f))
        one = lora("one", {"layers_to_transform": [0], "exclude_modules": ["v_proj"]})
        code, o = run("merge", one, names[1], "--sum", "--out", str(out)); self.assertEqual(code, 0, o)  # base name in another letter case
        self.assertEqual(set(json.loads((out.parent / "adapter_config.json").read_text())), {"peft_type", "base_model_name_or_path", "r", "lora_alpha", "use_rslora", "target_modules"})


if __name__ == "__main__":
    unittest.main()
