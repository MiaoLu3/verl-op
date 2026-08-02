# Setting up the conda env from scratch

For a fresh cluster, this is the minimum sequence to reproduce our
`verl-agent` conda env for ALFWorld RL with Qwen3 / Qwen2.5.

Target: Linux x86_64 with CUDA 12.x driver.

---

## 1. Create the conda env

```bash
conda create -n verl-agent python=3.10 -y
conda activate verl-agent
```

Python 3.10 is required — vLLM 0.11.0 has issues on 3.11+ and some deps
don't yet publish 3.12 wheels.

---

## 2. Install Python packages

Order matters: `vllm` pins a specific `torch` / `transformers` combo, so
install it first and let it pull compatible versions.

```bash
# --- core runtime ---
pip install vllm==0.11.0
pip install ray[default]==2.52.0
pip install flash-attn==2.7.4.post1 --no-build-isolation  # compiles ~30 min

# --- trainer deps ---
pip install tensordict accelerate peft hydra-core liger-kernel \
            codetiming datasets dill pyarrow "numpy<2.0.0" pandas \
            torchdata pre-commit wandb pylatexenc packaging \
            uvicorn fastapi tensorboard latex2sympy2_extended math_verify

# --- environment ---
pip install alfworld==0.4.2 textworld==1.7.0

# --- viewer (optional) ---
pip install flask

# --- install verl itself (must be inside the repo root) ---
pip install -e . --no-deps
```

`--no-build-isolation` for `flash-attn` is required — it links against
the installed `torch` and fails otherwise. If the target cluster lacks
a GPU for build, pre-build on a compute node and copy the wheel across.

`pip install -e . --no-deps` keeps our pinned vllm/torch versions from
being overwritten by verl's own (unpinned) `install_requires`.

---

## 3. Download the ALFWorld game data

Step 2 installs the `alfworld` python package but not the game files.
Fetch `json_2.1.1` (games) and `logic` (PDDL + grammar) via the CLI
that ships with the package:

```bash
export ALFWORLD_DATA=$HOME/.cache/alfworld    # or wherever you want
alfworld-download                             # ~2.6 GB (json_2.1.1 + logic)
# alfworld-download --extra                   # add the visual detectors (~few hundred MB) — we don't use these
```

If the target machine can't reach GitHub / storage.googleapis.com,
the tarball can also be fetched manually from the release page at
`https://github.com/alfworld/alfworld/releases` and unpacked into
`$ALFWORLD_DATA`. The expected layout after download is:

```
$ALFWORLD_DATA/
├── json_2.1.1/
│   ├── train/           # ~3553 games
│   ├── valid_seen/      # 140 games
│   └── valid_unseen/    # 134 games
└── logic/
    ├── alfred.pddl
    └── alfred.twl2
```

Every alfworld launch script (SFT / eval / DAgger) already exports
`ALFWORLD_DATA` at the top, but if you invoke `alfworld` code directly
make sure the env var is set — `recipe/alfworld/config_tw.yaml` expands
`$ALFWORLD_DATA/...` at load time.

Quick sanity check:

```bash
python -c "
import os, yaml
from alfworld.agents.environment import AlfredTWEnv
cfg = yaml.safe_load(open('recipe/alfworld/config_tw.yaml'))
env = AlfredTWEnv(cfg, train_eval='train')
print('alfworld data OK — num train games:', env.num_games)
"
```

---

## 4. Apply the alfworld patch

Upstream `alfworld==0.4.2` ships a `handcoded_expert` that occasionally
calls `random.choice(objs_of_interest)` on an empty list, raising
`IndexError: list index out of range` mid-rollout. This kills the Ray
actor and fails the whole job. Our fix adds a three-line guard at each
of the three call sites (lines ~269, ~308, ~317) so the expert falls
back to `examine <curr_recep>` when `objs_of_interest` is empty.

Run this patch script once after installing alfworld:

```bash
python <<'EOF'
import pathlib, alfworld
p = pathlib.Path(alfworld.__file__).parent / "agents/expert/handcoded_expert.py"
src = p.read_text()

# TAKE branch — insert a new `elif not objs_of_interest` clause before the else
old_take = (
    '            elif len(self.visible_objects) == 0 or not any(sub_param in o for o in self.visible_objects):\n'
    '                return "examine {}".format(self.curr_recep)\n'
    '            else:\n'
    '                obj = random.choice(objs_of_interest)\n'
    '                return "take'
)
new_take = (
    '            elif len(self.visible_objects) == 0 or not any(sub_param in o for o in self.visible_objects):\n'
    '                return "examine {}".format(self.curr_recep)\n'
    '            elif not objs_of_interest:\n'
    '                return "examine {}".format(self.curr_recep)\n'
    '            else:\n'
    '                obj = random.choice(objs_of_interest)\n'
    '                return "take'
)

# SLICE branch — extend the existing visible_objects check
old_slice = (
    '            if len(self.visible_objects) == 0:\n'
    '                return "examine {}".format(self.curr_recep)\n'
    '            else:\n'
    '                obj = random.choice(objs_of_interest)\n'
    '                knife'
)
new_slice = (
    '            if len(self.visible_objects) == 0 or not objs_of_interest:\n'
    '                return "examine {}".format(self.curr_recep)\n'
    '            else:\n'
    '                obj = random.choice(objs_of_interest)\n'
    '                knife'
)

# USE branch — same pattern as SLICE
old_use = (
    '            if len(self.visible_objects) == 0:\n'
    '                return "examine {}".format(self.curr_recep)\n'
    '            else:\n'
    '                obj = random.choice(objs_of_interest)\n'
    '                return "use'
)
new_use = (
    '            if len(self.visible_objects) == 0 or not objs_of_interest:\n'
    '                return "examine {}".format(self.curr_recep)\n'
    '            else:\n'
    '                obj = random.choice(objs_of_interest)\n'
    '                return "use'
)

fixed = src.replace(old_take, new_take).replace(old_slice, new_slice).replace(old_use, new_use)

changes = sum([old_take in src, old_slice in src, old_use in src])
if changes != 3:
    raise SystemExit(f"expected to match 3 patch sites, matched {changes}. check alfworld version.")

p.write_text(fixed)
print(f"patched {p} ({changes} sites)")
EOF
```

Verify it took:

```bash
python -c "
import pathlib, alfworld
p = pathlib.Path(alfworld.__file__).parent / 'agents/expert/handcoded_expert.py'
assert p.read_text().count('elif not objs_of_interest') + p.read_text().count('or not objs_of_interest') == 3, 'patch incomplete'
print('alfworld patch verified')
"
```

If the match count is wrong, the alfworld version on the new cluster is
probably different from `0.4.2`. Pin it explicitly in step 2.
