# From a new scene to a measured ladder

Use [the skill](heuristic-field-search/SKILL.md) with a coding agent or run the Python controller directly. Each budget gets a fixed control, a search winner and a choice made on validation. A choice can reuse a smaller program. The final report includes every test view.

## Fit a scene

Start from the repository root on Linux with Python 3.11 and a CUDA 12 GPU. The Drums study used an RTX 3060 with 12 GB VRAM. Use a separate environment. See the [Blender system packages](../README.md#run-a-preview) for headless machines.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r skills/heuristic-field-search/requirements.txt
python -c 'import torch, bpy, cupy, PIL; assert torch.cuda.is_available()'
```

Set `DATA` to the root of a standard NeRF Synthetic scene. Use centered scenes inside the fitting cube [−1.5, 1.5]³, 800 × 800 RGBA PNGs, posed cameras and a horizontal field of view. Expected files include `transforms_train.json`, `train/r_0.png` and their val and test counterparts. The default counts are 100/100/200. Custom counts use `--counts TRAIN VAL TEST`. A different dataset may need a new adapter.

```sh
DATA=/path/to/nerf_synthetic/drums
python skills/heuristic-field-search/scripts/search.py runs/demo \
  --data "$DATA" --scene drums --history replay \
  --caps 1000 5000 10000 20000 30000 --workers 2 --hours 6
python runs/demo/bundle/verify.py
```

Use `--history fresh` only for genuinely unused holdouts. For a shorter first run try `--caps 1000` in a new work directory. Caps are decimal bytes of the entire UTF-8 field file including decoding and fitted data. Library code, the fixed renderer, camera inputs and offline fitting are shared. Keep the dataset and work directories separate.

The default controller needs no agent service. It fits and serializes candidates, ranks training renders, adapts a refit per cap, freezes paired entrants, selects a frontier on validation and scores the frozen entries on test. It uses the algorithms shipped with the kit. Add `--agent-command agy` for four independent text proposals, a coverage check, a judge and a training-only reviewer. If fewer than three distinct primary mechanisms appear, a second batch gets new reasoning tasks. See [retaining a prior control](heuristic-field-search/references/plugins.md#preserve-an-earlier-result) for improvement studies. A bounded review can change which refits actually run. **New code requires a coding agent and review.** See [extending the search](heuristic-field-search/references/plugins.md) and the [agent bridge](heuristic-field-search/references/roles/bridge.md).

An unavailable agent stops an agent-assisted run by default. For unattended work, add `--allow-internal-fallback --agent-timeout 420` with `--agent-command`. A failed call or rejected review then switches to the internal policy and records `agent-fallback.json` for all remaining phases. The wall clock still applies. An explicitly supplied review file always has to pass validation.

Read `runs/demo/progress.jsonl`, `decision.json`, `champions.json` and finally `bundle/README.md`. Resume by repeating the command with the same settings. The clock starts on the first invocation and includes pauses. Increase `--hours` only when additional compute is available. Machine provisioning, billing and shutdown are external. Training is stochastic and may give different results on another system.

## Reuse the evaluator alone

The lower-level `harness.py` command below prepares an empty study for existing field files. It can replay earlier work without fitting.

## Try the checks without a dataset

Start at the repository root on Linux or macOS with Python 3.11. These commands need only the standard library. Use a new directory for each study.

```sh
python chair/check_harness.py
python skills/heuristic-field-search/scripts/harness.py runs/replay \
  --scene chair --caps 5000 10000 30000 --history replay
cp -R chair/models/. runs/replay/models/
cp chair/entrants.json runs/replay/
cd runs/replay
python run.py check entrants.json --strict
python run.py freeze entrants.json --strict
python run.py verify
```

This registers the [12 released fields](../chair/models). Strict mode requires a distinct file for every family and budget. In exploratory runs omit `--strict` to allow missing cells with warnings. The frontier always admits any smaller program. The lock covers the contract, evaluator, renderer and exact field files. Static inspection checks declared signatures and imports. Only run reviewed code in an isolated environment. The checks cannot sandbox Python or prove which data a fitter used.

## Reproduce the held-out evaluation

Keep the same shell in `runs/replay`. Install the [render dependencies](../requirements.txt) in the active environment first. Set `DATA` to an absolute path on a machine with the original NeRF Synthetic Chair dataset. Copy each split only when its stage opens. A full run renders 3,600 images. The [quick preview](../README.md) takes one camera.

```sh
DATA=/path/to/nerf_synthetic/chair
mkdir -p data/val
cp "$DATA/transforms_val.json" data/val/
cp -R "$DATA/val" data/val/
python run.py val
python run.py report
python run.py lock

mkdir -p data/test
cp "$DATA/transforms_test.json" data/test/
cp -R "$DATA/test" data/test/
python run.py test
python run.py pair test B5 D5
python run.py report --test
```

Read `val.csv`, `test.csv` and `frontier.csv`. Validation selects the best eligible program per family and across families. Ties favor smaller files, then names. Test scores are attached to the locked choices. Every registered control still runs. The harness checks the dataset hashes and probes 512 queries for agreement between scalar and batch APIs. To split work, use commands such as `python run.py val C5 D5` and complete all other names before locking. A completed run can be verified again. Use `--history replay` for a previously inspected benchmark.

## Try a different representation

Create another study. Give each entrant a directory under `models/` and add its family and decimal byte ceiling to [entrants.json](../chair/entrants.json). A program may import NumPy and must contain all learned data, special operators and decoding logic. The shared renderer expects these definitions.

| Function | Contract |
|---|---|
| `N`, `grid()` | Three interval counts and a scalar array of shape `N + 1`. The zero set is the surface, positive inside. |
| `pos(v)` | Floating grid indices of shape (n, 3) to world positions. |
| `values(v)` | Return scalar (n,), base RGB (n, 3) and directional features (n, k). |
| `color(C,D,d)` | Return RGB in [0,1] using the unit camera-to-origin direction. |
| `P(x,y,z,a,b)` | World position, azimuth and polar angle in radians to scalar, R, G, B. |

Before freezing, put only `transforms_train.json` and `train/` under `data/train/`. Compare programs on the same training views. For example, run `python run.py preview C5 --ids 0,13` for C5 and repeat for every entrant. Then run `python run.py screen entrants.json --ids 0,13`. Optional `point_error` and `probe_id` fields let the screen flag reversals between a shared point probe and rendered quality.

## How the agents worked

1. Give independent proposers only the input domain, observations, train statistics, cost and target interface. Ask for the stored state, a decoding equation, a failure prediction and an intervention. Keep one informed group to improve the strongest baseline.
2. Have a judge identify equivalent rewrites, hidden side information and unstable formulas. Request a counterexample that would disqualify each hypothesis.
3. Implement plausible candidates and fit continuous parameters on training data. Serialize early. Compare quantized programs on common views and record the bytes used. Keep examples where point predictions and image quality disagree.
4. Review the most informative failures. Test what happens when a proposed dependency is removed. Allocate a matched byte budget to the simpler alternative. Repeat on training data, then freeze entrants and run the evaluation above.

See the [proposal guide](heuristic-field-search/references/discovery.md), [worked CP and tri-plane examples](heuristic-field-search/references/examples.md) and [protocol](heuristic-field-search/references/harness.md). The released harness packages the original experiment's evaluator and adds stricter bookkeeping. It can replay the models without access to the agents or their conversations.
