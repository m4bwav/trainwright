# GitHub wiki (2026-11-19)

Pages for trainwright 0.1.0, written with wikiwright: Home, Getting-Started, Commands, Recipe-Format, Gates, Known-Issues, FAQ, Versions-and-Upgrading, Development, _Sidebar, _Footer.

- Status: live at https://github.com/m4bwav/trainwright/wiki. Rewritten for 0.6.0 on 2026-12-22, with two new pages (Comparing-Runs, ComfyUI-Queue).
- Verification: [2026-12-22-wiki-verify.py](2026-12-22-wiki-verify.py) runs every example in a temp folder with a throwaway TRAINWRIGHT_HOME, a stand-in base file, two pictures and a small script in place of a trainer. Output: [2026-12-22-wiki-verify.out.txt](2026-12-22-wiki-verify.out.txt). It replaces the script of 0.1.0.
- Update procedure: rerun the script, compare with the saved output (`wikiwright.py diffout`), paste the blocks that changed, then `wikiwright.py check` and `wikiwright.py outputs <wiki> <output> --address ''`. The footer, Versions-and-Upgrading and Development name the version.

## Facts the README of 0.1.0 lacked

- `new` writes `<name>.recipe.json`; `config` writes `<name>.recipe.yaml`.
- `hash --manifest` includes caption .txt and .jsonl files.
- `check --shallow` skips dataset hashes, GPU probe and disk floor.
- The GPU warning fires on memory over 6000 MB even at 0 % load.

## Inaccuracies and bugs found (both fixed in 0.1.1)

1. Bug: `config --trainer <anything but ai-toolkit>` without `--out` overwrites the recipe JSON with the trainer settings (`with_suffix(".json")` on `<name>.recipe.<trainer>`). Documented on Known-Issues; fix in tw.py `cmd_config`.
2. README quick start uses `my-style.json` / `my-style.yaml`; the real names are `my-style.recipe.json` / `my-style.recipe.yaml`.
