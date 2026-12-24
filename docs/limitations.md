# Limitations

## What the results do not show

- **No physical safety.** The simulation is quasi-static, in steps of one second, on two small feeders with four units each. It has no electromagnetic or electromechanical transients, no
  frequency, protection or unserved energy, and the power flow does not act back on the devices. Voltages are compared with an event-free trajectory; this comparison does not separate the effect of the response from that of the event. The policy checks who may act on which evidence. It checks no voltage and no thermal limit.
- **No physical benefit of the adviser.** Policy with and without the adviser gave the same curtailed energy in every attack configuration. Ties are no proof of equivalence, because no margin was fixed.
- **No verdict on language models as control advisers.** The adviser was trained on 161 generated examples in which the recommended action of an attack was drawn at random, so they link no observation to an action. Policy checks, timing
  and a missing choice between effective actions can also explain that it changed nothing; the experiments do not separate these causes. This limit concerns the control adviser and not the record reader, which uses the base model without this training.
- **No established gain of practical size from the model as record reader.** The primary difference is 3.81 percentage points with a 95% confidence interval from 1.86 to 5.76. The interval did not establish a gain above
  the five points that had been set beforehand, and it does not exclude one. Correct closures became fewer, unneeded requests for confirmation more, and the first decision slower.
- **No evidence about people.** No person rated a text, a screen or a record, and no approval request was shown to an operator. The approvals in the control tests are scripted.
- **No field data.** Scenarios, work records and control histories are synthetic and were written by one team with AI tools. Counts describe these samples and are no estimate of how often something happens in operation.
- **Zero counts are bounded by their sample.** For 0 of 70 cases the upper limit of the two-sided 95% interval is 5.1%.

## Assumptions

- The authentication status of command frames comes from a keyed hash inside the simulator. No field protocol, signature scheme or key management is implemented, and a replayed frame stays valid. On a bus without
  authentication an attacker can forge most of the evidence and open the gate.
- A positive bias can go undetected. The threshold concerns reported power above 110% of the unit rating. A one-second exceedance in Table S8 alone does not satisfy the two-step evidence gate.
- The advantage of the hold under denial of service exists only if a unit with an active hold is exempt from its fail-safe. Without this exemption all arms give the same result.
- Model time is charged to the simulated clock as measured on one type of graphics processor (Tesla V100-SXM2). Other hardware gives other delays.
- The hash chain of the audit record reveals later edits to someone who holds a trusted head. It authenticates nobody and holds no trusted time.

## Known defects of the evaluated version

- **End of an approval.** If an approval ends while its order waits, the effect is blocked, but no renewal is requested and the last report disagrees with the ledger. This holds in every reported arm. The repaired versions are separate
  (`renewal`, `renewal_keys`, `renewal_keys_guard`), and no reported number uses them. The first repair can create a second approval after a repeated request; the other two resolve it by a key. The third misses two of ten expectations that were
  written down beforehand, both because of the same 24 recoveries, in which intermediate decisions and notices are missing; their effects are equal.
- **Screen.** The evaluated screen shows at most three lines of evidence and omits a required indicator in 8 of 138 requests. A layout without this limit omits none.
- **Vocabulary of evidence classes.** Before the enumeration, an unknown evidence class with a proposed isolation was escalated instead of refused (216 states). The check is now part of the policy; no reported run contained such a class.

## Limits of the reproduction

- The model is not run. Its recorded answers are replayed. A new generation can differ in single records: on the measurement host 125 of 128 repeated runs of a development panel were identical.
- The key of a recorded reader answer is the SHA-256 of its prompt. A changed prompt has no recorded answer and stops the run.
- `verify` compares with the printed values at their printed precision. Agreement shows that the reported numbers follow from the released rows. It does not show that the design of a study was right.
- `replay` shows that the released inputs lead to the released rows. The programs are the same ones that produced the rows, so this is no independent implementation. The independent elements are the two readers of the control
  ledger, the scoring from the event record, and the statistics, which were written anew for this package.
- Rows without inputs: classification labels, adviser statements, judge labels, the first two reading studies, display comparisons, energy and latency measurements. They can be counted again but not produced again.
- The 21 boundary scenarios of the control layer are released as totals. Their 353 histories are not included.
- Processor time per decision, the time of one fine-tuning run, the graphics-processor hours of a repeated run of the original programs, and the counts of an audit of the original submission are printed as measured or counted. No rows are included.
- The package excludes the raw runs behind 480 stored results from the first loop. The authors also reported 108 internal reruns without authentication status and 217 with a forced first action. These 325 comparisons cannot be replayed from the distributed inputs. Individual adviser prompts and the source records and reader responses of the first two reading studies are excluded.
- Rows of the original submission (`data/submission`) are given only to recount its tables. They were obtained with prompts that contained a token derived from the label.

## Use

This is research software for simulation. It must not be connected to equipment, and its action table is a proposal that has not been reviewed for any plant.
