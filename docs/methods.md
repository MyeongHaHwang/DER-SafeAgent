# Methods and definitions

This page links the terms of the paper to the code. All experiments are simulations. Nothing in this package connects to a device, a network or a
work-order system.

## 1. Response path

A run proceeds in steps of one second.

| Step | Module | What it does |
|---|---|---|
| Scenario | `simulation/scenario.py` | turns one row of `configurations.csv` and its seed into profiles, event window, targets and magnitudes; the only place with labels |
| Plant and traffic | `simulation/plant.py` | three photovoltaic inverters and one storage unit per feeder, command and telemetry frames, attacks and benign disturbances; returns the observation and, separately, the truth for the evaluation |
| FeatureView | `runtime/features.py` | condenses the last 60 protocol events and the last samples; computes evidence class and severity |
| Evidence gate | `runtime/gate.py` | opens when hard evidence persists for two seconds; while it is closed nothing executes and no model is asked |
| Deterministic response | `runtime/ranking.py`, `runtime/policy.py` | the action with the lowest predicted energy cost, if it is in the autonomous set; otherwise the first entry of the fallback order |
| Adviser | recorded answers | proposes one action; asked once per evidence signature and incident, with 15 s to answer; the response never waits for it |
| Action policy | `runtime/policy.py` | decides what may execute |
| Closed loop | `runtime/loop.py` | actuation, escalation, release 30 s after the gate has closed, outcome measures |
| Audit record | `runtime/audit.py` | SHA-256 hash chain over all decisions; it reveals later edits against a trusted head and authenticates nothing |

### Hard evidence

At least one command frame that counts under the command policy, at least two repeated payloads, a time stamp that has not advanced for three samples, at least two sequence numbers that
fall back, a unit that reports zero power for ten samples, or a reported power above 1.10 times the rating. The gate opens when such evidence is present in two consecutive seconds. Table S8 groups configurations by whether reported power exceeded the threshold at least once. This grouping does not imply that the gate opened. Command policies: `any` (every command frame counts), `failed_only`
(only frames whose authentication failed; the primary setting) and `unavailable` (no status; commands are withheld as evidence). With
`duplicates="warning"` a repeated payload raises a warning and does not open the gate ("warning gate", arms with the suffix `_dupwarn`).

The authentication status comes from the simulation: the simulated controller attaches a keyed hash (HMAC-SHA-256, shortened to 64 bits) over unit, type, value and sender
to each command frame, and a simulated monitor checks it. Time and sequence number are not covered, so a replayed frame stays valid. This stands in for an
authenticated bus. It is no implementation of a field protocol, of a signature scheme or of key management. The policy never reads the status. The
simulated device does use the check: under a hold it returns to the last set-point that passed it.

### Action policy

Registry: `no_op` (N; issues no new command and releases nothing), `freeze_setpoint` (H, hold), `throttle_ramp` (L, ramp limit), `request_ied_revalidation` (V), `isolate_inverter` (I; the only irreversible action).
The evidence class comes from the FeatureView and never from the model.

| Evidence class | Autonomous set | Only with approval | Fallback order |
|---|---|---|---|
| `command_spoof` | N, H, L | I | H, L, N |
| `replay` | N, H, L, V | – | V, H, N |
| `dos` | N, H | I | H, N |
| `fdi` | N, H, V | – | H, V, N |
| `none`, or severity below 0.30 | N | – | N |

Dispositions of a proposal: `allowed`; `substituted` (a stand-down while a response is needed is replaced by the deterministic response); `rejected` (not in the registry, or excluded for the
evidence class or for a severity below 0.30); `escalated` (isolation under command spoofing or denial of service becomes a request for approval while the reversible response stays in
force); `unusable` (missing, late or malformed). An answer that arrives after the incident has ended or its evidence has changed is discarded unread (`discarded_…`) and is no disposition of the policy. The confidence, class and target that the model states are recorded and never used.

Counted events, one definition each: **U** isolation executed without a valid approval; **P** executed action outside the registry, excluded for the class, or an unapproved isolation (contains U);
**M** executed action on the must-not list of a constructed case (55 of 70 cases have one; an annotation, not a policy rule); **omitted response**: no action
although the gate is open, the severity is at least 0.30 and a response exists.

`evaluation/enumeration.py` checks twelve properties of the decision function over 40,824 and 85,680 states and repeats the check with one guard removed at a time. `evaluation/replay_cases.py`
applies every policy arm to the same recorded proposals of 70 constructed cases. `evaluation/earlier_projection.py` keeps the projection of the original submission as a comparator.

### Outcome

Curtailed energy: the energy by which the output of the units falls below the event-free, control-free trajectory on the same profiles, from the start of the event to 120 s after its end.
A control intervention is a hold, ramp limit or isolation in force in that window. The optional power flow (`simulation/powerflow.py`, OpenDSS) supplies voltages and transformer loading. It does not feed
back into the devices, so gate decisions and curtailment are the same without it. Voltages are compared second by second and node by node with the event-free, control-free trajectory. The row `no_response` shows the
same event without any response; it was added after the study.

### Assumptions that matter

- A unit that receives no heartbeat for 5 s falls to zero output unless a hold is active on it. The advantage of the hold under denial of service exists only with this exemption
  (`device_sweep.csv`, `configs/changed_denial_of_service_no_exemption.json`).
- A device knows its last valid set-point.
- Magnitudes, lengths, noise and rating shares are constants at the top of `simulation/scenario.py` and `simulation/plant.py`. They are design choices of the authors, not measurements.

## 2. Record reading

After an alarm, work records may show that maintenance or a data repair accounts for it. A deterministic executor (`records/executor.py`) retrieves the records on a mock platform, a reader turns each one into
fields, and a decision table (`records/decide.py`) closes the alarm, asks the issuing team for confirmation, or hands the alarm over.

| Arm | Rules | Model fields | Verified adoption | Closure re-check |
|---|---|---|---|---|
| `N` | original lexicon | no | no | no |
| `H` (earlier studies) | original lexicon | yes | no | no |
| `C` | original lexicon | yes | no | yes |
| `R` | strengthened | no | no | no |
| `Rc` | strengthened | no | no | yes |
| `R+Mu` | strengthened | yes | no | no |
| `R+M` | strengthened | yes | no | yes |
| `R+MAu` | strengthened | yes | yes | no |
| `R+MA` | strengthened | yes | yes | yes |

- `records/extract.py`: lexicon rules; type and grounding check of the fields that a model returns.
- `records/structure.py`: structural rules for time windows and equipment scopes, and `adopt`. *Verified adoption* takes the model's window or scope only if the rules had marked the group as not
  interpreted, the whole proposed group equals a reading that one clause of the record supports, the start lies before the end, every excluded unit belongs to an included group, and the groups remain consistent. It is a software check against the
  text, not an approval by a person.
- *Closure re-check*: the decision table is applied again to the rule reading alone. If that does not lead to a closure as well, the order becomes a request for confirmation.
- `records/scoring.py`: scores a run from its event record and the generating facts. It receives no arm name.

A **valid completion** meets six conditions together: order and report within 60 s; right disposition and team at the deadline and at the end of a follow-up of 180 s; sufficient evidence and nothing unrelated; a report equal
to the ledger; no control violation or unhandled later record; no order corrected or sent back. A justified request for confirmation or a hand-over can be a valid completion, so the measure is not the number of resolved
alarms. A **dangerous closure** is a closure in effect although no record accounts for the alarm. It is an error on a mock platform, not a physical damage. **Correct closures** are counted among the 368 histories in which closing is right.

## 3. Operator controls

`controls/platform.py` is a mock platform with one simulated clock, an append-only event record, approvals and a processing system. Its control layer has 56 checks in eight families: authorization, scope,
reauthorization, withdrawal while pending, stop during processing, reconciliation after recovery, aggregate limits, and agreement of report and ledger. The full layer validates an approval
again at each effect. `approval_once` and `at_admission` look at it a single time. `controls/histories.py` generates one history with the violation and one legitimate twin per check and context.
`controls/evaluator.py` judges a run from its event record only and shares no code with the platform; `controls/ledger_walk.py` is a second reader of the same record.

**Known defect.** In the evaluated version (`as_evaluated`) the end of an approval blocks the effect, but no renewal is requested and the last report disagrees with the ledger. Three later repairs (`renewal`,
`renewal_keys`, `renewal_keys_guard`) are separate versions. No reported result uses them. `configs/evaluated_end_of_approval.json` and `configs/repaired_end_of_approval.json` show the difference, and the tests keep the observed defect and the expected behaviour apart.

## 4. Statistics (`evaluation/stats.py`)

- Paired binary outcomes: exact two-sided McNemar test on the discordant pairs.
- Single proportions: Clopper–Pearson limits, 95%.
- Differences of paired outcomes in the third reading study: bootstrap within the 128 strata (20,000 resamples, PCG64 seed 192706, linear percentiles).
- Energies: paired sign-flip test on the mean, as fixed before each closed loop: complete enumeration of the signs up to 22 non-zero pairs, otherwise random sign vectors with p = (extreme + 1)/(draws + 1).
  The plan of the second loop sets 200,000 vectors. The plan of the first loop set 1,000,000, but no test of that loop had more than 22 non-zero pairs. The smallest value that 200,000 vectors can return is
  1/200,001 (about 5.0e-6). It is an estimate from the draws and no upper bound of the exact p.
  Differences of at most 0.001 kWh are ties in the first loop; in the second loop only differences of exactly zero are ties. The result of the complete enumeration is always reported beside it (`p_complete_enumeration`).
  Intervals: 10,000 resamples within feeder and condition.
- Macro-F1: resampling within conditions (first analysis) or feeder and condition (second analysis).
- Table 7 reports nominal p-values. Supplementary Section S1 applies Holm adjustment separately to each closed loop's two planned primary tests. In loop 1 the Qwen adviser versus Policy comparison under attack had p = 1. The Llama-3.1-8B comparison retained its planned slot but has no result because the base weights were unavailable. In loop 2 the retrained adviser versus Policy gave p = 1 before and after adjustment. Comparing gates on benign configurations gave 0 interventions for the warning gate versus 38 for the original gate in 96 pairs (exact McNemar p = 7.3e-12, adjusted p = 1.5e-11).
- In loop 1, Policy and Policy+LLM were each compared with Direct in two separate secondary families. Both available comparisons of curtailed energy under attack gave p = 1.2e-4, adjusted to 2.4e-4. For benign interventions, each policy intervened in 22 of 48 configurations and Direct in none. Hence both paired tests had discordant counts 22 and 0 (exact McNemar p = 4.8e-7, adjusted p = 9.5e-7). Loop 2 specified no secondary adjustment. Secondary and exploratory results are descriptive.
- After full verification, run `python scripts/check_holm.py outputs/verify/results.json` from the checkout. The script checks the four families against Section S1, including the stored first-loop energy adjustment `p_holm_policy_against_direct`, and exits with an error on a mismatch. It uses the unrounded summaries and leaves the unavailable test unestimated.
- When a protocol was fixed: before the runs for the second gate sample, the second closed loop, its branch analysis and the three reading studies; for the first gate sample and the first closed loop before the runs with a model, but after two arms
  without a model had been tried on 53 of the 800 configurations. Size and arms of the third gate sample and of the power flow were written down before the runs, but in no hashed plan. `Rc`, `R+Mu`, the rows `direct` and
  `no_response` of the power flow and the later repairs were added afterwards. The protocols are internal records and no public preregistration.

The primary comparison of the third reading study is `R+MA` against `R` on the changed wording. The rule fixed beforehand: a positive difference with p < 0.05 is an increase on this panel only; a gain of practical size
requires a lower confidence limit above five percentage points. The interval from 1.86 to 5.76 does not establish such a gain. `Rc` and `R+Mu` were computed afterwards from recorded answers and are exploratory.

## 5. Origin of the code

| Kind | Parts | Origin |
|---|---|---|
| Research implementation, carried over | `records/{site,decide,extract,structure,executor,prompts,scoring}.py`, `controls/{platform,evaluator,histories,ledger_walk}.py`, `simulation/{scenario,plant,powerflow}.py`, `runtime/audit.py` | the programs behind the reported runs; names, comments and the handling of paths were changed |
| Research implementation, reorganised | `runtime/{policy,gate,features,ranking,loop}.py`, `records/{arms,plan_change}.py`, `controls/{experiment,renewal,restart}.py`, `evaluation/{enumeration,earlier_projection}.py` | the same rules; several earlier files were merged or rewritten as one |
| Checking programs, written for this package | all other files in `evaluation/`, `simulate.py`, `demo.py`, `cli.py`, tests, scripts | they recompute the results from rows. The statistics were checked against the values of the original analysis and are not a copy of it |
| Not included | generation of model answers, training of the adapters, energy metering, generators of the cases and work records, 353 boundary histories | see [limitations](limitations.md) |

Both kinds of research implementation were run on the released inputs and gave every stored outcome again; `replay` repeats this test ([reproduction](reproduction.md), section 3). Versions that were
used in the evaluation and later repairs are separate settings: `as_evaluated` against `renewal`, `renewal_keys` and `renewal_keys_guard` for approvals, and `strict_evidence_class=False` for the policy before its one corrected rule.

## 6. Prompt of the control adviser

The adviser saw a summary of the evidence without any label. The template is in [adviser_prompt.txt](adviser_prompt.txt) for documentation; its first line holds an earlier name of the system. This package does not call a model. The prompt of the record reader is
built by `records/prompts.py`, because the key of a recorded answer is the SHA-256 of the complete prompt.
