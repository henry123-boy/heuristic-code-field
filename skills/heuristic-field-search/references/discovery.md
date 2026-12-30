# Open search for a new representation

Use this path when an agent should invent a representation or extend the reviewed implementations. Keep a record of the user brief, available inputs, authorized compute, byte ceilings and test history. Separate proposal, implementation and measurement so another researcher can identify where each idea entered the experiment.

## Give each proposer the same blind task

Use [the bridge](roles/bridge.md) with a trusted text agent in an isolated context. Before starting, inspect [the brief](roles/brief.txt) for agreement with the real observation contract, resources and byte limits. The bridge supports a custom brief for different conditions. An independent proposer should receive only that brief. Keep the repository, scene ID, prior prompts, historical formulas, scores and other replies inaccessible. A fresh working directory provides no security boundary.

A minimal prompt for an independent proposer follows.

> Given only these observations, query requirements and resource limits, describe a program another agent can implement. What must it store? How will it turn a query into a prediction? Explain how to fit it, account for every byte, and simplify it for the smallest budget. Predict one observable failure and specify a training-only experiment that would make you abandon the idea.

Collect the replies independently before comparing them. If a proposer has already seen an example, retain its advice as an informed proposal. Keep the original proposals private unless reviewed and approved for release.

## Judge and implement

1. Ask the judge to compare the stored information, computations, cost and failure predictions. Reject hidden inputs, uncounted scene constants and unsupported inference dependencies. Group equivalent proposals. Select a feasible experiment and a simpler matched control. Reserve time for full evaluation.
2. Record a short decision for each proposal. Distinguish an existing plugin that implements the idea, a partial approximation, a genuinely new implementation and a deferred idea. State what changed between proposal and code.
3. For new code, assign a coding agent a separate development workspace containing only the authorized training split. Write the fitter and single-file exporter against [the field contract](harness.md). Inspect the trainer and its approved plugin list in the study's `search/` directory. Register a new implementation only after reviewing the code and tests. Never run raw model replies or let a proposal choose an arbitrary module path.
4. Test the smallest and largest requested files early. Check bounds, numerical stability, inference dependencies, measured source bytes and agreement between fitting and exported queries. Use a fresh interpreter for each reviewed program. Keep failed exports and their causes in the experiment record. If the idea needs a different renderer, open a separate comparison and rerun its baseline.

## Alternate training and review

Compare a fixed recipe with the search branch under identical byte ceilings. Pick common training views in advance. Fit short pilots, export them and measure actual rendered error. Keep training cost, seeds and byte allocation alongside quality. If a point metric and a rendered image disagree, inspect the visible errors before dropping a candidate. Initial convergence can differ between implementations.

Send the reviewer a curated JSON record with `"split": "train"`, candidate IDs, measured errors, byte counts, costs, remaining compute and failed cases. Exclude paths, credentials and held-out evidence. Ask for one change, its predicted effect, a fair control and a stopping rule. Run the experiment before requesting another review. For each decision, record whether the measured result supported the prediction. Keep this record separate from the release bundle.

To test whether two programs fix different errors, optionally use [behavior.py](../scripts/behavior.py). Save aligned NumPy arrays in an NPZ with keys `target`, `parent` and one key per candidate. Use identical samples, units and ordering. The leading axis should hold at least two views or independent groups.

```sh
python scripts/behavior.py probes.npz > behavior.json
```

Run this command from the skill directory. Positive `reduction` means the candidate lowered training error. `cosine` compares changes relative to the parent. `blend_extra` estimates whether a combination improves over the stronger candidate across alternating groups. Charge both implementations and any mixing parameters when evaluating an actual combination. These diagnostics allocate trials and cannot replace full scoring.

## Decide when to stop

Stop when the target is met, the evaluation reserve is reached, the user pauses work or the remaining hypotheses cannot be distinguished with the resources left. Test claimed mechanisms by disabling the relevant change and by returning its saved bytes to a retrained control. Document differences in compute or initialization. For close results, inspect paired views and repeat training seeds if time permits.

Choose one control and one search candidate at each ceiling using training evidence. Freeze them before validation. Select on validation, lock, then score every registered control on test. Retain both the paired comparison and the budget frontier. Any proposal motivated by test outcomes belongs to a later study with an explicit benchmark history.

Report the strongest supported conclusion. An independently proposed idea, a measured improvement, a successful repeat and transfer to another scene are distinct claims. A new program alone gives no evidence of historical novelty.
