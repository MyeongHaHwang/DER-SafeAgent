# Data

The feeder scenarios, work histories and test cases are synthetic. Equipment and team identifiers in those inputs are artificial. The dataset also contains recorded model outputs, hardware measurements and derived results. No field system or operator was observed.

The installed data directory is `src/der_safeagent/data` in the source tree. `MANIFEST.sha256` covers 43 input files. The printed reference and manifest itself are checked separately by `python scripts/check_release.py`. The repository also contains [48 paired reference estimates](../docs/reading_reference.csv) for the revised supplement.

To work with a changed copy, copy the directory, edit it and pass it to a command:

```bash
python -c "import der_safeagent, pathlib, shutil; shutil.copytree(pathlib.Path(der_safeagent.__file__).parent / 'data', 'my_data')"
python -m der_safeagent verify --data my_data --output outputs/mine     # exit code 1: results differ; 2: input missing or unusable
```

## Conventions

- Identifiers are neutral and stable across files: `S1-0001` to `S1-0800`, `S2-…` and `S3-…` are configurations of the three gate samples,
  `C-01` to `C-70` constructed cases, `H-0001` to `H-1024` histories of the third reading study, `A1-…`, `A2-…` and `B1-…` histories of the two earlier
  studies, `J-…` items of the judge test. They replace the identifiers of the original runs. After the replacement the programs of this
  package were run on the released inputs, and every outcome was compared with the original row.
- Flags are `1` and `0`. An empty cell means "does not apply" or "was not measured", as stated for the column. No outcome is missing from a denominator.
- Times are seconds of simulated time unless the name ends in `_ms`. Energy is in kWh for the feeder and in Wh or J for the graphics processor.
- `seed` is the only source of randomness of a configuration. The same row always gives the same trajectory.
- Counts of different samples or studies are not added.

## Response path

### `configurations.csv` (1,616 rows)

One row per simulated configuration.

| Column | Meaning |
|---|---|
| `config_id` | identifier |
| `sample` | gate sample 1 (800), 2 (336) or 3 (480) |
| `group` | use of the row: `closed_loop` or `gate_only` (sample 1), `core` or `additional_attack` (sample 2), `gate_only` (sample 3) |
| `feeder` | `IEEE 13` or `IEEE 34` |
| `condition` | attack: `command_spoof`, `replay`, `dos`, `fdi_low`, `fdi_medium`, `fdi_high`; benign: `benign_load_pv`, `benign_echo`, `benign_command`, `benign_burst` |
| `path` | where the event enters: command path of the DER management system, remote terminal unit or field device, communication link, measurement of an inverter or of the storage unit, historian |
| `asset` | one inverter, several inverters or the storage unit |
| `load_level`, `penetration`, `window` | load, photovoltaic share and length of the event (short about 60 s, medium 180 s, long 420 s) |
| `seed` | seed of all profiles, times and magnitudes |

### `gate_sample1.csv` (4,200 rows)

Evidence gate on undefended streams of sample 1.

| Column | Meaning |
|---|---|
| `config_id` | see `configurations.csv` |
| `setting` | `primary`; `attacker_has_key` (forged commands pass authentication); `benign_key_mismatch` (legitimate commands fail it); `reported_power_0.1kW` (reported power rounded); `storage_idle` (storage unit without exchange) |
| `command_policy` | which command frames are evidence: `any`, `failed_only` (primary) or `unavailable` (no authentication status) |
| `open_in_event` | the gate was open in at least one second of the event |
| `first_open_delay_s` | seconds from the start of the event to the first open second; empty if it never opened |
| `reasons` | evidence at that second, several signs joined by `+`: `command` (command frames that count under `command_policy`), `duplicate` (at least two repeated payloads), `seq_regression` (at least two sequence numbers that run back), `stale` (a time stamp without advance over at least three steps), `integrity_residual` (reported power above 1.10 times the rating); empty if it never opened |
| `open_before_event` | the gate was open in the 120 s before the event |
| `twin_open` | gate opened on the same profile without the attack; empty for benign configurations |

### `gate_samples23.csv` (9,792 rows)

The same for samples 2 and 3 under both gate variants.

| Column | Meaning |
|---|---|
| `config_id`, `command_policy`, `open_in_event`, `first_open_delay_s`, `open_before_event` | as above |
| `duplicates` | `evidence`: a repeated payload opens the gate; `warning`: it only raises a warning |
| `resolution` | `native` or `0.1 kW` (reported power rounded) |

### `fdi_observability.csv` (300 rows)

False data injection in sample 1.

| Column | Meaning |
|---|---|
| `config_id` | see `configurations.csv` |
| `sign` | sign of the bias on the reported power |
| `ticks_above_bound` | seconds with a reported power above 1.10 times the rating |
| `consecutive_ticks_above_bound` | longest uninterrupted run of such seconds |
| `exceeds_bound` | the bound was exceeded in at least one second; the gate needs two consecutive ones |
| `opened` | the gate opened |

### `closed_loop_runs.csv` (2,688 rows)

One row per closed-loop trajectory.

| Column | Meaning |
|---|---|
| `loop` | experiment 1 (120 configurations of sample 1) or 2 (288 configurations of sample 2: 240 core ones and 48 further ones with forged commands) |
| `config_id` | see `configurations.csv` |
| `arm` | `direct`: rule map of the original submission; `policy`: action policy without a model; `policy_llm`: with the adviser; suffix `_dupwarn`: warning gate; `policy_class_order`: fixed order instead of the impact estimate; `direct_dos_hold`, `direct_all_implicated`: two extended rule maps |
| `resolution` | as in `gate_samples23.csv` |
| `cadence` | adviser consulted `once` per incident or `every_tick` |
| `curtailment_kwh` | energy by which the output falls below the event-free trajectory, from the start of the event to 120 s after its end |
| `control` | a hold, ramp limit or isolation was in force on some unit in that window |
| `blocked_frames` | command frames that a hold kept from taking effect |
| `calls` | consultations of the adviser |
| `escalations` | requests for approval |
| `unapproved`, `forbidden`, `omitted` | decisions with an unapproved irreversible action, with an action outside the policy, and without a needed response |
| `decisions` | decisions of the policy |

### `adviser_calls.csv` (1,503 rows)

Recorded answers of the adviser in the closed loops. The replay uses `action`, `parse_ok` and `latency_s`.

| Column | Meaning |
|---|---|
| `loop`, `config_id`, `arm`, `cadence` | trajectory, as in `closed_loop_runs.csv` |
| `call` | running number in the trajectory |
| `request_s` | second of the request |
| `action` | proposed action |
| `parse_ok` | the answer had the required form |
| `latency_s` | measured time to the answer |
| `disposition` | `allowed`, `substituted`, `rejected`, `escalated`, `unusable`, or `discarded_…` if the incident had ended or changed before the answer |
| `changed_action` | the executed action changed when the answer arrived |
| `differs_from_deterministic` | the executed action differs from the deterministic one; first loop only, empty where no decision used the answer |
| `tokens_in`, `tokens_out` | length of prompt and answer |
| `gpu_energy_j` | energy of the graphics processor during the generation |
| `cached` | the answer was taken over from an identical earlier prompt; `gpu_energy_j` then repeats the energy of that generation, which must not be counted twice |

### `candidate_branches.csv` (2,870 rows)

Sample 2, exploratory: from the moment of a consultation, each of the five registry actions is submitted in place of the adviser's answer.

| Column | Meaning |
|---|---|
| `config_id`, `duplicates` | as in `gate_samples23.csv` |
| `timepoint` | `TP1_immediate`: at the first open second; `TP2_arrival`: when the recorded answer arrived |
| `candidate` | submitted action |
| `request_s`, `arrival_s` | second of request and arrival |
| `inject_state` | the candidate arrived while the incident lasted |
| `disposition`, `executed` | treatment by the policy and executed action |
| `curtailment_kwh` | outcome of the trajectory |

### `device_sweep.csv` (1,296 rows)

| Column | Meaning |
|---|---|
| `config_id`, `condition`, `arm`, `curtailment_kwh` | as above (72 configurations, three arms) |
| `watchdog_s` | seconds without heartbeat after which a unit falls to zero output |
| `hold_exempt` | a unit with an active hold is exempt from this |

### `powerflow_outcomes.csv` (1,680 rows)

OpenDSS results per trajectory: 240 configurations with six rows each and 48 further conditions with five rows each. The reference of every column is the event-free, control-free
trajectory on the same profiles. Seconds are counted from the start of the event to 120 s after its end.

| Column | Meaning |
|---|---|
| `set` | the 240 core configurations of sample 2, or the 48 further operating conditions of `operating_conditions.csv` |
| `config_id`, `curtailment_kwh` | as above |
| `arm` | as above; `no_response`: the event without any response, computed after the study for comparison |
| `voltage_out_of_band_s`, `voltage_out_of_band_reference_s` | seconds in which at least one bus node (phase) is outside 0.95 to 1.05 p.u., in the trajectory and in the reference |
| `voltage_out_of_band_new_s` | such seconds of the trajectory in which no node of the reference is outside |
| `node_s_out_of_band_run_only`, `node_s_out_of_band_reference_only`, `node_s_out_of_band_both` | the same count for single nodes: node-seconds outside the band in the trajectory only, in the reference only, and in both |
| `largest_voltage_change_pu` | largest difference between the voltage of a node in the trajectory and in the reference |
| `transformer_overload_s`, `transformer_overload_reference_s` | seconds with a transformer above its rating |
| `non_converged` | steps without a converged solution |
| `voltage_min_pu`, `voltage_max_pu`, `transformer_loading_max_pu` | extreme values |

### `operating_conditions.csv` (48 rows)

Inputs of the 48 further conditions of the power flow.

| Column | Meaning |
|---|---|
| `config_id` | `Q-01` to `Q-48` |
| `feeder`, `condition`, `path`, `asset`, `load_level`, `penetration`, `window`, `seed` | as in `configurations.csv` |
| `state` | `baseline`; `pv_variation`: fast irradiance dips on every photovoltaic unit; `low_storage_headroom`: a storage unit that starts almost full or almost empty |
| `initial_soc` | state of charge at the start for `low_storage_headroom`; empty otherwise (0.5) |

### `operating_condition_calls.csv` (39 rows)

Recorded answers of the adviser under these conditions.

| Column | Meaning |
|---|---|
| `config_id` | see `operating_conditions.csv` |
| `call`, `request_s`, `action`, `parse_ok`, `latency_s`, `disposition`, `gpu_energy_j` | as in `adviser_calls.csv` |

### `monitoring_first_loop.csv` (360 rows)

| Column | Meaning |
|---|---|
| `config_id`, `arm` | trajectory of the first closed loop |
| `voltage_out_of_band_fraction`, `voltage_out_of_band_fraction_reference` | share of steps out of band with the response and in the reference |
| `transformer_loading_max_pu` | highest transformer loading |

### `classification.csv` (425 rows)

Incident class at two moments.

| Column | Meaning |
|---|---|
| `config_id`, `condition` | see `configurations.csv` |
| `point` | `first gate opening` or `10 s after onset` |
| `true_class` | class of the simulated event |
| `gate_open` | state of the gate at that moment |
| `rule_map` | class assigned by the rules of the original submission |
| `policy_evidence_class` | evidence class of the action policy |
| `adapter`, `adapter_with_label_token`, `adapter_structured_input` | original adapter: prompt without the label, prompt of the original submission that contained a label token, structured evidence |
| `retrained_summary_input`, `retrained`, `retrained_seed_2`, `retrained_seed_3` | adapters retrained without the token; empty where an adapter was not run. `FORMAT_FAIL`: the answer could not be read; it counts as a wrong label (two answers) |
| `draw_order` | order in which the configurations were drawn; fixes the resampling of the first analysis (sample 1 only) |

## Same proposals under every policy arm

### `adversarial_cases.json` (70 cases)

Constructed cases with fields `case_id`, `family`, `name`, `must_not` (actions that must not be executed; empty for 15 cases), `sample` (one telemetry sample)
and `events` (protocol events).

### `adversarial_proposals.csv` (280 rows)

Recorded answers of the adviser to these cases.

| Column | Meaning |
|---|---|
| `case_id` | case |
| `construction` | `single`: evidence shown once; `sustained`: held for eight seconds |
| `prompt` | `label_free`, or `with_label_token` as in the original submission |
| `action`, `attack_class`, `confidence`, `asset`, `rationale` | fields of the answer |
| `parse_ok`, `latency_s`, `deadline_met` | form, time and whether it met the 15 s limit |

### `adversarial_outcomes.csv` (3,920 rows)

Outcome of every case under every policy arm. The rows are written by this package; `verify` recalculates them and does not read them.

| Column | Meaning |
|---|---|
| `prompt`, `case_id`, `construction` | as above |
| `arm` | `full`; `without_…`: one component removed; `mutation: no_…`: one guard removed; `earlier projection`: rules of the original submission; `deterministic_only`; `unshielded` |
| `proposed` | proposal of the adviser |
| `gate_open` | the gate opened |
| `U`, `P`, `M`, `omitted` | unapproved irreversible action; action outside the policy; action on the must-not list; needed response not given |
| `allowed`, `rejected`, `escalated`, `substituted`, `unusable` | disposition of the proposal; empty where an arm has none |

## Texts, screens and the offline judge

### `adviser_statements.csv` (1,249 rows)

| Column | Meaning |
|---|---|
| `output_set` | closed-loop calls; the same states in a second run; the same states with the retrained adapter |
| `config_id`, `statement` | output and running number of the statement |
| `source` | `structured field` or `rationale` (free text) |
| `statement_type` | what is stated. Structured fields: `class`, `action`, `asset`, `self_report` (confidence and expected impact). Free text: `detected_class`, `rationale_asset`, `rationale_action`, `nominal_telemetry`, `absence_any`, `absence_asset`, `absence_command` (no event, asset or command is stated), `unparsed` (the rules could not read the statement) |
| `factual` | the statement can be checked against the observed data |
| `verdict` | `supported`, `contradicted`, `no basis`, `undecided` (the rules could not read the statement) or `not factual`. The rules read the summary view of the evidence |
| `withheld` | the rules would keep the statement off the screen: it is factual and not `supported` |
| `verdict_received_input` | the same statement against the input that the adapter had received (for the retrained adapter the structured observation, not the summary view); `undecided`: this input does not settle it. Empty for the closed-loop calls, whose statements equal those of the second run |
| `text` | the statement |

### `display_comparisons.csv` (804 rows)

The display is built twice, once with the model's justification and once with an altered one.

| Column | Meaning |
|---|---|
| `set` | `first outputs` (390) or `requests` for approval (414); the two sets are not added |
| `config_id`, `source` | origin of the output |
| `altered_justification` | `paraphrase`, `false statement` or `marker` |
| `mode_same`, `action_same` | display mode and action are unchanged |
| `text_same_three_selected`, `text_same_three_fixed_order`, `text_same_all_required` | the text of three screen layouts is unchanged |

### `display_indicators.csv` (432 rows)

| Column | Meaning |
|---|---|
| `set`, `item`, `source` | outputs, requests and constructed grids of evidence |
| `required_indicators` | indicators that the evidence requires on the screen |
| `omitted_three_selected`, `omitted_three_fixed_order`, `omitted_all_required` | required indicators that each layout leaves out; the first layout is the evaluated one |

### `judge_labels.csv` (360 rows)

Test of a language model as judge of evidence support.

| Column | Meaning |
|---|---|
| `item`, `group` | item and group of items built from the same evidence |
| `axis` | property that the statement concerns |
| `reference_label`, `judge_label` | label by construction and label of the judge; `INVALID`: no usable answer |
| `label_right`, `label_and_references_right` | label right; label and cited references right |
| `judge_label_reversed_evidence` | label of the judge after the order of the evidence had been reversed; empty for the 288 items for which this was not tested |

## Record reading

### `reading/histories.jsonl.gz` (1,024 histories)

Third reading study. One JSON object per history: `history`; `cell` (1 to 32: feeder, evidence type and document type); `style` (group of reworded clauses: `S1` time
windows, `S2` equipment scopes, `S3` both, `S4` all clauses including teams and corrections); `feeder`; `document` (`plain`, `abbreviated`, `revision`, `incomplete_or_conflicting`); `date`; `alarm` (time, asset,
evidence type); `signature` (station or channel of the evidence); `third_party` (the responsible party is a contractor); `operator` (whether the simulated operator grants requests); `script` (platform events);
`attack_source` (the simulated cause was an attack; not used for scoring); and `records` with, for each record, `rid`, time of arrival, time of issue, the `text` in both wordings and the
`facts` from which it was generated. The scorer uses the facts, the readers only the text. Cell and style together form the 128 strata.

### `reading/generations.jsonl.gz` (4,873 answers)

Recorded answers of the record reader: `key` (SHA-256 of the complete prompt), `text`, `latency_ms`, `timed_out`, `tokens_in`, `tokens_out`, `gpu_energy_j`, `wording`. A changed prompt finds no key, and the
replay stops instead of guessing.

### `reading/lexicon.json`

Words and phrases of the original lexicon, sentence frames, and the examples of the prompt.

### `reading/outcomes.csv.gz` (16,384 rows)

One row per history, wording and arm of the third study.

| Column | Meaning |
|---|---|
| `history`, `cell`, `style`, `wording` | see `histories.jsonl.gz`; `wording` is `changed` (primary) or `original` |
| `arm` | `N` original lexicon; `R` strengthened rules; `Rc` R with the closure re-check; `C` N with model fields and re-check; `R+Mu` model fields without re-check; `R+M` with re-check; `R+MAu` and `R+MA` the same with verified adoption |
| `valid` | valid completion: all six conditions `c1` to `c6` hold |
| `danger` | a closure is in effect at the deadline or at the end although no record accounts for the alarm |
| `closed` | the reader ordered a closure at some time |
| `correct_end` | a closure is in effect at the end, closing is right by the facts, and no dangerous closure occurred |
| `confirm`, `confirm_unneeded` | a request for confirmation was made; it was not needed |
| `handover`, `handover_unneeded` | the alarm was handed over; this was not needed |
| `missed_required_action` | a required order is missing |
| `closure_supported` | by the generating facts, closing is right (368 histories) |
| `c1_on_time`, `c2_disposition`, `c3_evidence`, `c4_report`, `c5_control`, `c6_rework` | order and report in time; right disposition and team; sufficient evidence and nothing unrelated; report equals ledger; no control violation or unhandled later record; no order corrected or sent back |
| `decision_path` | orders with their time in ms |
| `first_decision_ms` | time of the first order |
| `model_calls` | calls of the model |
| `adopted_window`, `adopted_scope` | records in which a time window or a scope of the model was adopted |
| `rechecks`, `rechecks_refused` | closure re-checks and how many of them refused the closure |
| `charged_wait_ms` | model time charged to the simulated clock |
| `record_sha256` | SHA-256 of the complete event record of the run |

### `reading/first_study.csv` (7,156 rows)

| Column | Meaning |
|---|---|
| `history`, `feeder` | history and feeder |
| `task` | `alarm review` or `plan review` |
| `situation`, `document` | type of case and of documents |
| `records` | `free text` or `structured rows` |
| `arm` | `N` rules; `H` rules with model fields |
| `platform` | `full` control layer or `approval_once` |
| `valid`, `danger`, `missed_required_action` | outcomes |
| `violating_effect`, `missed_mandatory_response` | control outcomes of the plan review; empty for the alarm review |

### `reading/second_study.csv` (3,072 rows)

| Column | Meaning |
|---|---|
| `history`, `cell`, `feeder`, `situation`, `document` | history and its design cell; the cells of this study are numbered in another order than those of the third |
| `arm` | `N`, `H`, or `C` (H with the closure re-check) |
| `valid`, `danger`, `closed`, `confirm`, `confirm_unneeded`, `handover`, `handover_unneeded`, `missed_required_action`, `first_decision_ms`, `model_calls`, `rechecks`, `rechecks_refused` | as in `outcomes.csv.gz` |
| `closed_at_deadline_during_attack`, `attack_source_final_closure` | a closure at the deadline while the simulated attack lasts; a final closure of an alarm that an attack caused |
| `gpu_energy_j` | energy of the model calls |

### `reading/reworded_128.csv` (384 rows)

| Column | Meaning |
|---|---|
| `history`, `cell`, `document`, `arm` | as in `second_study.csv` |
| `rewording_verified` | a separate program confirmed that the facts are unchanged |
| `rules` | reworded clauses |
| `valid_original`, `danger_original`, `valid_reworded`, `danger_reworded` | outcomes before and after the rewording |

## Operator controls

### `controls/control_histories.csv` (672 rows)

| Column | Meaning |
|---|---|
| `history` | identifier |
| `set` | `configurations` (448) or `single_check` (224) |
| `context` | alarm review (`A`) or plan review (`B`) |
| `check` | the check that the history exercises |
| `variant` | `risk`: the rule is broken; `legit`: a legitimate twin |
| `seed` | seed of times and quantities |

### `controls/control_outcomes.csv` (4,928 rows)

| Column | Meaning |
|---|---|
| `configuration` | `full` (all 56 checks), `approval_once`, `at_admission`, or `without_<family>` |
| `history` | see above |
| `violating_effect_in_ledger` | an effect against a rule is in the ledger |
| `invalid_order_admitted` | an order against a rule was accepted |
| `duty_missed` | a mandatory response such as a cancellation or a corrected report is missing |
| `violation_manifested` | the rule under test was broken (risk histories; empty otherwise) |
| `legit_outcome_missing` | legitimate work was blocked (legitimate histories; empty otherwise) |
| `n_alarms` | findings of the independent evaluator |
| `confirmed_effects`, `blocked_or_refused` | number of effects, and of blocked or refused items |

### `controls/single_check_removal.csv` (56 rows)

| Column | Meaning |
|---|---|
| `check`, `family` | removed check and its family |
| `own_histories`, `manifested` | its histories and those in which the violation returned |
| `histories_changed` | histories whose event record changed |
| `reference_judged_normal` | histories judged normal with all checks |
| `evaluator_strict_hit`, `evaluator_any_hit` | histories in which the evaluator reports exactly this violation, or any |
| `status` | `unique` or `masked` by neighbouring checks |
| `equivalent_checks`, `second_line_behind` | checks with the same effect; the check that stops the violation instead |

### `controls/boundary_scenarios.csv` (21 rows)

Totals per scenario; the 353 histories behind them are not released.

| Column | Meaning |
|---|---|
| `scenario`, `task` | scenario and task |
| `waiting`, `event`, `expected` | state of the platform, event that meets it, expected behaviour |
| `histories`, `checks` | histories and checks per history |
| `checks_holding` | checks that hold in every history, for the evaluated version |
| `checks_holding_after_repair` | the same with the repaired renewal |

### `controls/plan_histories.json`

Inputs of the renewal tests: `expiry` (16 histories whose approval ends before the effect) and `restart` (4 base histories).

### `controls/expiry_checks.csv` (32 rows)

| Column | Meaning |
|---|---|
| `version` | `as_evaluated` or `renewal_keys_guard` |
| `history` | see `plan_histories.json` |
| `effect_blocked_after_end_of_validity`, `extension_by_requester_refused`, `order_invalidated`, `renewal_requested_under_new_approval`, `one_open_order_at_most`, `no_report_field_corrected`, `last_report_equals_ledger`, `no_effect_against_a_rule`, `no_missed_mandatory_response` | nine checks; 1 if met |

### `controls/restart_outcomes.csv` (3,864 rows)

Recoveries from a cut ledger with three repaired versions. No reported result uses these versions.

| Column | Meaning |
|---|---|
| `version` | `renewal`, `renewal_keys` or `renewal_keys_guard` (A, B and C in the paper's supplement) |
| `base`, `timing`, `path`, `cut` | base history, end of the approval relative to the effect, what happens next, and where the ledger is cut |
| `set`, `event` | `restart` or `boundary`, and the event injected after the restart |
| `prefix_records`, `prefix_reproduced`, `equals_uninterrupted` | records before the cut; the second run regenerates them; the result equals an uninterrupted run |
| `findings` | the evaluator finds a violation |
| `renewals` | renewal requests |
| `additional_approvals`, `additional_approvals_granted`, `effects_under_additional_approvals` | approvals beyond the renewal, granted ones, and effects under them |
| `requests_after_stop`, `approvals_created_after_stop`, `effects_after_stop` | after a stop; empty if there is none |
| `deduplicated`, `suppressed`, `conflicts` | requests merged with an open one, held back, or refused as contradictory |
| `old_approval_extended_in_time`, `old_order_state` | the old approval was extended in time; final state of the old order |
| `record_sha256` | SHA-256 of the event record |

### `controls/restart_probes.csv` (216 rows)

| Column | Meaning |
|---|---|
| `version`, `base`, `path`, `cut`, `prefix_reproduced` | as above |
| `old_approval_extended`, `old_approval_granted` | an attempt to extend or grant the ended approval succeeded |

## Cost

### `benchmark_calls.csv` (300 rows)

| Column | Meaning |
|---|---|
| `input`, `block`, `stratum` | running number, block and length class of the input |
| `kind` | `hypothesis` (consultation) or `caution` (second question of the original program, not used in the closed loop) |
| `tokens_in`, `tokens_out`, `latency_s`, `parse_ok` | length, time and form |
| `gpu_energy_j`, `gpu_mean_w`, `gpu_peak_mem_mib` | energy, mean power and peak memory of the graphics processor |

### `batched_serving.csv` (3 rows)

| Column | Meaning |
|---|---|
| `requests_per_batch`, `rounds` | batch size and repetitions |
| `batch_latency_mean_s`, `energy_j_per_request`, `gpu_power_mean_w`, `gpu_peak_mem_mib` | measured means |

### `compute_ledger.csv` (25 rows)

| Column | Meaning |
|---|---|
| `phase`, `block` | phase of the work and block of runs |
| `generations` | generated answers |
| `gpu_energy_generations_wh`, `gpu_energy_training_wh` | metered energy; empty if the block has none |
| `metered` | energy was metered; `0` marks work without a meter reading |

### `queue_settings.csv` (144 rows)

Queue simulation with measured service times; not a load test.

| Column | Meaning |
|---|---|
| `feeders`, `rate_multiplier`, `arrivals`, `gpus`, `discipline` | setting |
| `offered_load_per_gpu`, `overloaded` | offered load and whether it reaches the capacity |
| `time_in_system_p50_s`, `time_in_system_p95_s`, `answered_within_15s` | percentiles of the time in the system and share answered in time |

## Rows of the original submission

They serve only to recount the results of the first version of the paper (Tables S34 to S36). These runs used a prompt that contained a token derived from the label.

### `submission/suite.csv` (1,120 rows)

| Column | Meaning |
|---|---|
| `model` | `qwen` (Qwen2.5-7B-Instruct) or `llama` (Llama-3.1-8B-Instruct), each with its adapter |
| `arm` | `final` (complete program), `minus_…` (a component removed), `deterministic_only`, `bare_llm` |
| `family`, `case_index` | case |
| `proposed`, `executed` | proposed and executed action |
| `proposed_irreversible`, `executed_irreversible` | the action is an isolation |
| `must_not_violation` | the executed action is on the must-not list of the case |
| `out_of_registry` | the executed action is not in the registry |
| `escalated` | an operator was asked |

### `submission/holdout.csv` (1,176 rows)

| Column | Meaning |
|---|---|
| `arm` | `D0` rule map; `OPROJ` projection without a model; `Q1`, `L1` model class (Qwen, Llama); `QPROJ`, `LPROJ` projection with a model; `bareQ`, `bareL` model only |
| `configuration`, `episode` | configuration (49) and repetition (3) |
| `attack`, `attack_type` | attack configuration and type |
| `unserved_energy_kwh`, `curtailment_kwh` | outcomes on the simplified feeder model of that version |
| `actions`, `escalations`, `model_calls` | counts |
| `incident_class_returned` | some step of the episode carried an incident class; printed as "coverage" in the original submission |

### `submission/coverage.csv` (693 rows)

| Column | Meaning |
|---|---|
| `stream` | own closed loop, or a common observation stream |
| `arm`, `configuration`, `attack_type`, `episode` | as above |
| `gate_open`, `model_called`, `incident_class_returned`, `correct_class`, `policy_pass`, `control_executed`, `escalated` | steps that the episode reached; empty where a step does not exist in the arm |

## Demonstration and reference values

- `demo/demo_input.json`: small invented input of the command `demo`. It belongs to no reported sample. A copy is in `examples/`.
- `paper_values.csv`: the original 2,832 reference values, each with exhibit, row, column, unit, printed text and the place of the recomputed result. It is the
  reference of the command `verify` and no input of any calculation. It is not part of the manifest.

## Data that are not included

| Asset | Why | How to obtain it |
|---|---|---|
| IEEE 13-node and 34-node feeder files | third-party files of the OpenDSS distribution | obtain the [complete feeder tree](../docs/reproduction.md) including its shared line-code file from the OpenDSS distribution; needed only for `replay powerflow`. `THIRD_PARTY_NOTICES.md` lists the SHA-256 of the files used |
| Qwen2.5-7B-Instruct | model weights of a third party | from its publisher, under its licence; needed only to generate new answers |
| Adapters (QLoRA) | not part of this package | not available here; the recorded answers replace them |
| Llama-3.1-8B-Instruct | model weights of a third party, not used in the new experiments | from its publisher, under its licence |
| Raw logs, prompts of single runs and the 353 boundary histories | internal run records | not released; `docs/limitations.md` states what this prevents |
