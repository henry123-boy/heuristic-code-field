# Add an algorithm to a study

Run from the repository root. Keep evaluation data off the fitting host until each lock for strict separation. A local single-command run enforces the access order in software, without filesystem isolation. Keep all credentials outside training jobs.

## Start from an anonymous brief

Follow the [agent bridge](roles/bridge.md) on a controller. In a blind study do this before showing coding examples to proposers. Record proposals, the judge's choice and what was actually implemented. An ordinary automatic run uses the packaged algorithms even if a text agent proposes something different.

On the GPU host initialize the study. The commands below assume the default five caps and 100/100/200 images. Replace the scene ID, data path, remaining time and history status as appropriate.

```sh
KIT=skills/heuristic-field-search
WORK=runs/exploration
DATA=/path/to/nerf_synthetic/drums
study() {
  python "$KIT/scripts/search.py" "$WORK" --data "$DATA" \
    --scene drums --history replay --workers 2 --hours 6 "$@"
}
study --until init
```

## Implement an idea

Ask a coding agent to deliver a self-contained training module with a top-level `build(cap, variant, config)`. See [a complete implementation](../assets/search/fourier.py), [training loop](../assets/search/trainer.py) and [objective](../assets/search/optim.py). The config has `center` and `half` vectors derived from the training views. The algorithm chooses its own state, decoding operations and quantization at each cap. It shares the camera, proxy objective and final surface interface.

- Expose trainable CUDA tensors in `vars`, a scalar `lr` and optionally `batch` and `rate_weight`. Keep tensor shapes static for CUDA graph capture. Implement `rate()` as a scalar tensor. Optional hooks are `initialize(target)` and `clamp()`.
- Implement `expand(frac, noise)` for training and quantized inference. Implement `predict(points, state, only=False)` on normalized positions. Return the scalar for geometry-only queries and seven channels for joint queries. The training surface level is 0.48. See the objective for the angle-dependent `rgb` hook.
- Return the full standalone NumPy source from `export()`. Include learned bounds and all scene-specific data. Follow the [field contract](harness.md). The trainer checks bytes and compares exported scalar values against 1,024 random probes. The renderer checks the query interface. Review RGB parity separately for novel heads.

Review the code before use, including dependencies and data access. On a trusted machine record its SHA-256, then pass that reviewed digest. Admission checks source identity and interface syntax. Plugins run as Python and must be trusted. Test new implementations on disposable training studies first.

```sh
python "$KIT/scripts/admit.py" "$WORK" /path/to/new.py \
  --name example --minimum 5000 --variants 2 \
  --sha256 "$REVIEWED_SHA256" --description "Description of the hypothesis"
study --until pilots
```

The controller will train both variants at each applicable ceiling. A plugin that fails or exceeds the byte limit stops the study. Successful fits are retained. A second failure after an automatic retry requires investigation. Resume a transient failure using the same command. For changed code or a changed plan, start a new work directory. Preserve the failed study as evidence.

## Choose a refit and finish

For an external review, copy only `diagnostics.json` to the controller. Run the bridge review with the original proposal log. Copy the resulting `review1.reply` back to the GPU host. It can only choose existing families, variants, mask weights, learning-rate factors and schedule lengths. The new run starts from an independent seed. To let the built-in policy decide, omit the review file.

```sh
study --review-file /path/to/review1.reply --until freeze
# Supply the validation split after plan.lock.json exists.
study --until val
# Supply the test split after test-lock.json exists.
study --until test
python "$WORK/bundle/verify.py"
```

Inspect `decision.json`, `trials.json` and `train.json`. Each cap retains one baseline and the best non-control training preview. Validation considers every eligible frozen file. Test evaluates all frozen files and reports the choices already made. Keep any post-test ideas for a new study marked as replay.
