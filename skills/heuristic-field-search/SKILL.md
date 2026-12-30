---
name: heuristic-field-search
description: Search for compact executable 3D fields from posed NeRF Synthetic images. Use for a new scene's byte versus PSNR ladder, independent agent proposals, representation transfer, or a review of field compression experiments.
---

# Heuristic Field Search

Given a scene and a compute budget, deliver runnable field programs, a fixed baseline at each byte ceiling and the best measured validation choices with their test results. If the user requests a plan or review, keep the work analytical.

## Choose how to search

- **Automatic search.** Use the built-in policy to fit and compare reviewed implementations. A configured text agent can advise on proposals and training evidence. Record which suggestions affected actual runs. The available implementations bound this search.
- **Open search.** When the user wants new representations, have coding agents turn selected proposals into tested implementations before admission. Follow [the discovery loop](references/discovery.md). A CLI reply alone cannot create a plugin. Keep the automatic baseline for comparison.
- **Transfer or replay.** Freeze the prior operators and refit the permitted parameters on the new scene before testing structural changes. For existing programs use [the evaluation harness](references/harness.md) directly.

## Run an automatic study

Install the dependencies in requirements.txt and the CUDA build of PyTorch 2.5.1. Use an authorized Linux machine with Python 3.11, a CUDA 12 GPU, the fitting dependencies and Blender's Python package. The skill has no rental or credential management. Keep the compute deadline separate from any machine lease.

1. Locate the original scene directory with `transforms_train.json`, `train/r_0.png` and corresponding validation and test splits, or a staging directory of separate split ZIPs. The supported surface protocol uses 800 × 800 RGBA images, camera-to-world poses and horizontal field of view from the JSON. Check compatibility before fitting. Treat a different observation or rendering protocol as a separate study.
2. Set a new work directory, scene ID, ascending decimal byte caps, worker count and time limit. Mark previously inspected benchmarks as `replay`. Use `fresh` only for genuinely unused holdouts. Keep raw evaluation data outside the training workspace. A directory layout alone cannot isolate untrusted code.
3. From the repository root, adapt this example to the requested scene and authorized budget. With a standalone skill, use the path to its own `scripts/search.py`.

```sh
python skills/heuristic-field-search/scripts/search.py runs/drums \
  --data /path/to/nerf_synthetic/drums --scene drums --history fresh \
  --caps 1000 5000 10000 20000 30000 --workers 2 --hours 6
```

The default uses the built-in policy. Add `--agent-command agy` for a configured text agent. Read [the agent bridge](references/roles/bridge.md) before sending prompts. For blind proposals share only the anonymous task. Keep the scene name, prior solutions, algorithm suggestions and held-out observations out of the prompt and accessible context. If that separation fails, label the proposal informed.

## Detect repetition before spending compute

Count distinct ways of storing and reconstructing geometry, then count the proposals actually implemented. Check the agent coverage log. Review each budget's fallback independently. Preserve a trial ledger with separate statuses for proposed, implemented, trained and measured. For an improvement run [retain the previous control](references/plugins.md#preserve-an-earlier-result) when available. Keep retrieved prior solutions separate from blind discoveries. A larger list of allowed algorithms alone gives no assurance that the controller tried them.

## Check the handoff between stages

- During fitting, use only training observations. Compare actual exported files on the same training views. Measure byte cost after decoding logic, transforms and all scene-specific parameters are embedded in `world.py`. Exclude only shared libraries, offline fitting, the common renderer and camera inputs. Check that query results survive export.
- Before opening validation, require a distinct control and search file per cap. Freeze the files and the evaluation protocol. If a cap fails, report the missing result and the cause. Preserve every locked study.
- Choose the frontier on validation. Each cap admits smaller files, with ties broken by fewer bytes then name. Lock the choices and all controls before opening test. Reserve time for full rendering. Never tune with test feedback.
- Verify the finished release with `python WORK/bundle/verify.py`, replacing `WORK` with the study path. Follow the bundle README to replay a preview. The verifier checks recorded data. Independent pixel verification requires rerendering.

## Report the evidence

Return the bundle path, paired results, actual bytes, validation-selected frontier, test scores and per-view records. Distinguish a smaller file reused at a larger cap from an independently fitted entry. Report failures, time spent, agent involvement and any manual edits. State which checks actually ran. Describe the best observed programs within this search budget. A ladder from one scene cannot establish a universal scaling law.

For deeper analysis consult [ladder statistics](references/ladder.md). Keep [earlier search methods](references/search.md), [worked examples](references/examples.md) and [the historical study](references/lego.md) available to informed reviewers **after** independent proposals are recorded.
