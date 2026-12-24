# Reproduction

## Locked installation

Use Python 3.12 on Linux x86-64 for the reference run. From an unpacked repository or a Git clone, start with a new environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps .
python -m pip check
python scripts/check_release.py
```

The lock file fixes the run-time and test packages. Building a wheel also requires setuptools. To check the reference plots and optional solver, install the additional pins with `python -m pip install -r requirements-optional.txt`. Other supported Python environments can install the declared version ranges using `python -m pip install ".[test]"`. Use the repository root for all commands. No model or network is needed for replay after installation and local provision of the required inputs.

Use a new or empty output directory for each command. For example, replace `outputs/verify` with `outputs/verify_2` on a second run. An existing nonempty output directory is rejected to prevent mixing different runs.

## Levels

| Level | In Table S37 | Meaning |
|---|---|---|
| row recomputation | rows | the printed value is calculated again from released result rows |
| run from inputs | replay | the program is run again from released inputs, and the result is compared with the released rows or the printed values |
| stored-generation replay | replay | the same, with recorded model answers in place of the model |
| aggregate check | aggregate | only totals are released; they are compared with the printed values |
| separate asset needed | replay, with files that are not contained | needs files that are not included |
| not supported | none | printed as measured or counted earlier; no rows are included |

[paper_results.csv](paper_results.csv) states the level for each table and figure, with input files, command, expected output and tolerance.

## 1. Recompute the reported values

```bash
python -m der_safeagent verify --output outputs/verify
python scripts/check_release.py --results outputs/verify
python scripts/check_holm.py outputs/verify/results.json
```

The command answers two separate questions. First, are the data files the released ones? It checks SHA-256 hashes for the 43 listed inputs (`--integrity-only` stops here). Second, do the rows lead to the printed
values? It compares the 2,832 entries in the baseline reference with their recomputed counterparts. Some use aggregate counts. The revised paired table has its own reference and test.

| Output | Content |
|---|---|
| `verify.json` | status of the files, status of the recomputation, changed files, number of compared values, every difference |
| `results.json` | all recomputed results with full precision |
| `values.csv` | one row per printed value: exhibit, row, column, printed, recomputed, equal |
| `exhibits/` | the same, one file per table or figure, for example `table_9.csv` |
| `paired_reading.csv` | 48 estimates from the matched histories, including four exploratory additions |
| `additional_exploratory.json` | the four exploratory additions for use with the supplementary table generator |

The [paired analysis](paired_reading.md) explains how to read these outputs. `scripts/check_release.py --results` requires a complete default verification. It checks the flags, identities and printed values of the baseline run and compares the matched estimates to [an independent recount](reading_reference.csv). For a subset or custom reference, read the corresponding `verify.json` and `values.csv` directly.

Tolerance: counts must be equal; other values may differ by half a unit of the last printed digit. Exit code `0`: everything equal; `1`: the comparison was completed and a value or a file differs; `2`: an input or an optional package is missing or unusable, nothing was compared, or the command failed. Single parts can be
chosen, for example `--sections reading gate`.

Expected: `2832 of 2832` printed values equal, `43 of 43` files as released. Time: about 2.5 minutes on one processor core, 1.5 minutes on four; about 350 MB of memory per process.

## 2. Draw the figures

```bash
python -m pip install ".[figures]"
python scripts/make_figures.py outputs/verify/results.json outputs/figures
```

This draws the eight panels of Figures 2 and 3 from the recomputed results, one PDF file per panel. Figure 1 is a diagram.

## 3. Run the experiments again

```bash
python -m der_safeagent replay reading --limit 40 --output outputs/replay_part     # a small part first
python -m der_safeagent replay all --workers 2 --output outputs/replay
```

| Part | Runs | Compared with |
|---|---|---|
| `gate` | 13,992 gate decisions of three samples | `gate_sample1.csv`, `gate_samples23.csv` |
| `loops` | 2,688 closed-loop trajectories, with recorded adviser answers | `closed_loop_runs.csv` |
| `branches` | 2,870 branches | `candidate_branches.csv` |
| `devices` | 1,296 trajectories under other device assumptions | `device_sweep.csv` |
| `cases` | 70 cases under every policy arm, two prompts | `adversarial_outcomes.csv` |
| `policy` | 126,504 decision states | no violation of twelve properties |
| `reading` | 16,384 runs of the third reading study, with recorded reader answers | `reading/outcomes.csv.gz`, including the hash of every event record |
| `controls` | 4,928 runs and 56 single-check tests | `controls/control_outcomes.csv`, `controls/single_check_removal.csv` |
| `renewal` | 3,864 recoveries, 216 probes, 32 end-of-approval tests | `controls/restart_outcomes.csv`, `controls/restart_probes.csv`, `controls/expiry_checks.csv` |

What has to be run is derived from the inputs and the design of each experiment, not from the stored outcomes. Every replayed row is compared with the stored row of the same id, field by field; for the reading study
these fields include the adopted model fields, the orders with their times, the six conditions of a valid completion and the hash of the event record. `replay.json` lists every difference with the id of the row, and
`rows/` holds the replayed rows with a column `equal`. A stored row that is missing, occurs twice or belongs to no run counts as a difference. Expected: no difference in any part; exit codes as for `verify`. Time: about 3 processor hours in total (3 to 6 minutes with 80 processes). Use `--limit` or single parts on a small machine:
`--limit` selects the first inputs for gate, loops, branches, devices, reading or power flow. Gate and power flow have separate input sets, each limited to this count. Cases, policy, controls and renewal always run in full. `--workers` sets the process count. Use `--workers 2` on a small machine. Fewer processes reduce memory use.

### Power flow (optional)

Obtain the IEEE test cases separately. The local reference check used `dss-extensions/electricdss-tst` at revision `3b208397160213cae4a9e2d0a7d1aa3528ce26e1` under `Version8/Distrib/IEEETestCases`. Preserve file names, line endings and the layout. The two local `IEEELineCodes.DSS` files are redirects to a shared file one level up. The 13-bus model reads its coordinate CSV. Copying only the two bus directories is insufficient. Review the files and use trusted inputs.

```bash
python -m pip install -r requirements-optional.txt
python scripts/check_feeders.py /path/to/IEEETestCases
python -m der_safeagent replay powerflow --feeders /path/to/IEEETestCases --workers 2 --output outputs/powerflow
```

The first script checks six files without running the solver. A hash mismatch can mean a different revision or line endings. See [third-party notices](../THIRD_PARTY_NOTICES.md) for details.

The power-flow replay solves 240 core configurations with six trajectories each and 48 additional conditions with five each, plus event-free references. These 1,680 comparisons cover curtailment, transformer loading and voltages down to node level. They do not constitute a separate Policy+LLM solve on the core 240. Use `verify --sections power_flow` to recompute summaries from recorded rows when the solver files are unavailable. Ordinary `replay all` omits the solver.

### What each command detects

| Change of the released data | Detected by |
|---|---|
| a file is missing | every command that needs it: message and exit code `2`; the first question of `verify` also names it |
| a file differs from the released one | `verify`, first question |
| a value differs although the list of hashes was changed as well | `verify`, second question, if a printed value depends on it; otherwise `replay` |
| a row is missing or occurs twice | `verify` stops or reports another total; `replay` names the row |
| the ids of two rows are exchanged | `replay`; sums stay the same, so `verify` can notice it only by the hash |

The tests make these changes in temporary copies.

## 4. Single experiments

```bash
python -m der_safeagent simulate configs/evaluated_denial_of_service.json --output outputs/dos
python -m der_safeagent simulate configs/repaired_end_of_approval.json --output outputs/renewal
```

Files whose name starts with `evaluated_` use the version behind the reported results. `changed_` and `repaired_` mark a changed assumption or a later repair; their results are not part of the paper's tables. `configs/new_configuration.json` is a
template for a configuration of your own.

## 5. Tests

```bash
python -m pytest -q
```

The tests cover the policy, the gate, the closed loop, the readers, the controls, the scoring, the statistics, the data dictionary and the commands. They also change copies of the released data on purpose and require that `verify` or `replay` notices it. Tests whose name starts with
`test_observed_defect` reproduce a known defect of an evaluated version. They are no statement of safety.

## 6. Seeds

| Random part | Seed | Place |
|---|---|---|
| profiles, noise, times and magnitudes of a configuration | column `seed` | `configurations.csv`, `operating_conditions.csv` |
| measurement noise of a constructed case in the single presentation | 20261217 with a checksum of the name of the case | `evaluation/replay_cases.py` |
| scripted histories of the control layer | column `seed` | `controls/control_histories.csv` |
| random sign assignments of the energy tests | 20261217 | `evaluation/stats.py` |
| intervals of the closed loops | 20261217 (first), 371712 and 371731 with a number per contrast (second) | `evaluation/summaries.py` |
| intervals of the device assumptions | 261220 | `evaluation/summaries.py` |
| intervals of the classification | 20261217 (four classifiers), 371721 (retrained adapters) | `evaluation/summaries.py` |
| intervals of the first, second and third reading study | 1736249946, 261219, 192706 | `evaluation/summaries.py`, `evaluation/stats.py` |

All generators are those of NumPy (PCG64) except for the control histories, which use the generator of the Python standard library. The recorded model answers were generated with greedy decoding, without a seed.

## 7. What cannot be repeated here

New model answers, the training of the adapters, energy measurements, and the study parts listed in [limitations.md](limitations.md). A new generation needs the model weights from their publisher and a graphics processor with at least 10 GB of memory; the
prompts are in `records/prompts.py` and [adviser_prompt.txt](adviser_prompt.txt).
