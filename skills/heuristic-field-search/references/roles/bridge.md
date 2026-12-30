# Independent proposals and training review

Run these commands from the skill directory. Use a private working directory and a text-only agent that cannot read project files or evaluation data. The commands send the brief, proposals and any supplied diagnostics to the configured agent. Each call starts in a fresh temporary directory. This separates working directories, without enforcing a filesystem sandbox.

```sh
R=/path/to/new/proposal-log
python scripts/agents.py propose --root "$R" --agents 4 --workers 4
python scripts/agents.py judge --root "$R" --agents 4 --diversify
```

The default [brief](brief.txt) contains the observation and output interfaces, hardware, time and byte limits. It omits the object name, examples and representation hints. If the counts or caps change, pass the same `--counts TRAIN VAL TEST` and `--caps B1 B2 ...` to every stage. Only the training count enters the brief. A custom `--brief FILE` replaces the entire task description verbatim. Check any custom brief before sending it.

Proposals are identified by number. The [judge](judge.txt) sees all proposals after they finish and writes a recommendation to `judge.reply`. The executing agent must implement and test it. Responses are plain text. The bridge never executes them.

After a training round, supply a small JSON object with `"split": "train"` and the real training measurements. Keep the candidate identifiers, actual file sizes, costs, failure diagnostics and remaining budget. Remove paths, credentials and all held-out results. The bridge rejects obvious split errors, but provenance is the caller's responsibility.

```sh
python scripts/agents.py review --root "$R" --round 1 --input /path/to/train1.json
python scripts/agents.py review --root "$R" --round 2 --input /path/to/train2.json
```

Each [review](review.txt) receives the original task, the preceding decision and the supplied training diagnostics. Run the next training experiment before asking for the next review. Stop reviews before opening validation. Prompts, replies and stderr are logged. Repeating a stage reuses completed replies if prompts match. Use a new root for a different task or independent run. Keep raw logs private unless reviewed for publication.

The default command is `agy`. To substitute another trusted local text CLI, add `--command 'python /absolute/path/to/agent.py'` to each call. It receives the prompt on stdin and returns plain text on stdout. Arguments are parsed without a shell. Set `--timeout` in seconds if needed.

## Check actual coverage

The main controller uses `--diversify` for judging. A separate call groups primary proposals by stored structure and the operation that reconstructs geometry. A new bandwidth, quantizer or color head alone does not make a new primary family. With four proposers the default target is three groups. Below that threshold the bridge requests one more batch using different reasoning tasks, without naming a representation or sharing old proposals with inventors. It groups the full pool once and records the partition in `coverage.json`. A run with insufficient coverage remains marked as such. Text classification is a judgment and should be audited.

The judge sees one nomination per primary family and must inspect all fallback ideas separately by byte cap. Inspect the full replies before implementation. A unique tiny program can otherwise disappear inside a proposal whose main design is a duplicate. A nomination is evidence of a proposed mechanism only. Link each implemented alternative to a training recipe, measured byte count and a trial ID. Report deferred ideas separately. Omitting `--diversify` in the standalone command reproduces the original single-batch judge.
