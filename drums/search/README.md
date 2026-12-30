# What did the agents discover?

Four independent agy prompts converged on essentially the same idea. For each point, interpolate a few small 2D maps and multiply each feature by a 1D profile on the perpendicular axis. Combine all three orientations with a small nonlinear function. This is a known vector–matrix factorization. Four similar answers give limited evidence of exploration.

The proposers got [one anonymous brief](proposals/brief.txt) plus a proposal number. It specified posed images, byte caps, a fixed surface renderer, point queries and a time budget. It contained no object name, example formula, earlier score or suggested representation. Separate working directories reduced context sharing. This tests a prompt protocol. It cannot rule out pretrained knowledge.

[Proposal 1](proposals/1.txt) · [2](proposals/2.txt) · [3](proposals/3.txt) · [4](proposals/4.txt) · [Judge](proposals/judge.txt) · [Training review](proposals/review1.txt)

## What actually ran

Coding agents implemented the candidates and adapted existing camera, training and evaluation code. The judge favored a lifting transform with reflected directions and proposed a sinusoidal control. We retained a fixed Fourier control, included the sinusoidal model as a challenger and tested simpler versions of the judge's proposal. We used axis-aligned training bounds, a common surface proxy and fixed-width packing. We did not implement every proposed coding trick or use a separate inner holdout.

| ID | Fitted program | Caps |
|---|---|---|
| B | [Fourier features and a quantized network](../../skills/heuristic-field-search/assets/search/fourier.py), fixed control | All five |
| F | Same family with shifted frequency bands | All five |
| S | [Sinusoidal network](../../skills/heuristic-field-search/assets/search/siren.py) | All five |
| V | [Spatial planes × axis profiles](../../skills/heuristic-field-search/assets/search/wave.py) | 5–30 kB |
| W | Same family with separable lifting | 5–30 kB |
| L | [Lifted factors with an angular head](../../skills/heuristic-field-search/assets/search/reflect.py), estimated normals and reflected directions | 5–30 kB |
| D | Same angular head layout, normals masked and direction used directly | 5–30 kB |
| R | One independent refit per cap, following the review | All five |

A shared training-only reconstruction from the 100 posed views provided bounds and warm-up targets. The optimizer used 2,400 warm-up steps, 6,000 ray fitting steps and 1,400 recovery steps for initial candidates. Different architectures use different amounts of compute. Each export includes all parameters, bounding transforms, decoding logic and point queries. An export check compares scalar values at 1,024 random points. It does not establish RGB parity for all directions.

We screened the actual exported programs at training views 0, 13, 26, 39, 52, 65, 78 and 91. These are **in-sample** scores. The reviewer saw [31 training rows](diagnostics.json) and proposed five [concrete actions](decision.json). The controller applied the action block only. Each refit started at a new seed with changed mask loss, learning rate and duration. Other suggestions in the review remained untested. This comparison cannot isolate the effect of any one hyperparameter.

The first pilot run needed export fixes and a restart after a CUDA worker crashed. The controller now runs each fit in a separate process, checks hashes on resume and retries a failed fit once. The live study used parallel launch scripts during development, an off-host agy controller and staged transfers. A clean GitHub checkout also completed the automatic path with a 1 kB cap and a 96/2/2 fixture drawn entirely from training images. That smoke test contributes no benchmark rows.

## Follow the evidence

- [All training scores](training.csv) include losing candidates. [Recipes](trials.json), [fit records](fits.json), [training results](train.json) and [unselected programs](alternatives/) preserve the decisions.
- Each cap promoted one fixed control and the best distinct challenger by mean training preview PSNR. [Ten frozen programs](../models/) were evaluated on all 100 validation images. Validation chose the best eligible program per byte ceiling, allowing smaller files.
- The GPU host received validation after the entrants were locked and test after validation selection was locked. All ten programs were scored on all 200 test images. [Per-view data](../per-view.csv) covers both splits. The test results cannot change which files appear on the frontier.
- Run `python search/check.py` and `python verify.py` from `drums/`. The first checks training files, applied actions and promotion. The second checks the released measurements, locks and bundled previews. Neither command retrains a field.

## Repeat the search

Follow [installation](../../skills/) and [dataset preparation](../dataset/). From the repository root run the following for the recorded agents' choices.

```sh
python skills/heuristic-field-search/scripts/search.py runs/drums-replay \
  --scene drums --data runs/input-drums --history replay --hours 6 \
  --workers 3 --review-file drums/search/proposals/review1.txt
```

This reuses the review decisions. For a new run in a new directory, omit the review file to let the internal policy choose or replace it with `--agent-command agy` to obtain new proposals and a bounded training review. An agent can add a reviewed implementation using the [extension protocol](../../skills/heuristic-field-search/references/plugins.md). Results may differ with seeds, scheduling and hardware.
