<p align="center">
  <img src="./DER-SafeAgent_Logo.png" alt="DER-SafeAgent" width="1000">
</p>

<h3 align="center">
  A simulation test bed for language-model-assisted incident response in distributed energy resources.
</h3>

<br>

DER-SafeAgent studies whether a deterministic policy can prevent both unapproved actions and the omission of a required response. In a separate work-record task, it tests whether a language model helps interpret an alarm history before an operator decides what to do.

[Run the example](#quick-start) · [Methods](docs/methods.md) · [Reproduction](docs/reproduction.md) · [Results by table](docs/paper_results.csv) · [Data dictionary](data/README.md) · [Limitations](docs/limitations.md)

> **Research use in simulation only.** The code replays recorded model outputs on a CPU. It has no interface to a live feeder, control room or field device. A policy-compliant action can still be physically unsafe.

## Quick start

Use Python 3.12 for the reference environment. Run these commands from the repository root on Linux or macOS. For PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` in place of the `source` command.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m der_safeagent demo --output outputs/demo
```

For the exact versions used for verification, start in a fresh Python 3.12 environment and follow the [locked installation](docs/reproduction.md). No model weights, GPU or network calls are required after installation. Each run needs a **new or empty output directory**. Use a different output name to keep a previous result.

## How it works

```mermaid
flowchart LR
    A[Simulated telemetry] --> B[Evidence gate]
    B -->|Open| C[Action policy]
    B -->|Request| D[Recorded proposal]
    D -->|Advisory only| C
    C -->|Permitted action| E[Simulated device]
    C -->|Isolation request| F[Approval check]
    F -->|Approved| E
```

The gate checks evidence at successive time steps. The policy selects among five registered actions and supplies a fallback for an invalid or missing proposal. Inverter isolation requires approval. The work-record experiments use a separate simulated platform with withdrawal, stop and expiry events.

## What the experiments found

| Experiment | Observed result | Interpretation |
|---|---|---|
| Identical proposals in 70 constructed cases | Unapproved isolations fell from 7 to 0 and omitted responses from 52 to 0. | The upper endpoint of each two-sided 95% interval for 0/70 is 5.1%. |
| Adding a control adviser to Policy | Curtailed energy was unchanged in all 72 and 144 paired attack configurations. | No improvement was observed. Equivalence was not tested. |
| Policy versus Direct, second loop | Mean difference under attack was −4.12 kWh per configuration (95% CI −6.09 to −2.38). Policy intervened in 38 of 96 benign configurations. | Under denial of service, the benefit depended on the watchdog exemption. |
| Reworded records, R+MA versus R | 688 versus 649 valid completions out of 1,024. Difference +3.81 percentage points (95% CI 1.86 to 5.76, exact p = 0.000618). | This combines model fields, verified adoption and a closure re-check. The interval does not establish a gain above five points. |
| Costs of that reading configuration | Correct closures changed from 193 to 185, dangerous closures from 27 to 16, unnecessary confirmation requests from 67 to 150 and median first-decision time from 1.25 to 7.93 seconds. | A valid completion can include a justified request or handover. No operator evaluated the trade-off. |
| Approval at each effect | In 224 scripted histories, prohibited effects occurred in 152 with one-time approval and in 0 with revalidation. | The evaluated system still has an [approval expiry defect](docs/limitations.md). Its repairs are separate experiments. |

## Reproduce the results

```bash
python scripts/check_release.py
python -m der_safeagent verify --output outputs/verify
python scripts/check_release.py --results outputs/verify
python scripts/check_holm.py outputs/verify/results.json
python -m der_safeagent replay reading --limit 8 --workers 2 --output outputs/reading_demo
```

| Output or command | What to check |
|---|---|
| `verify.json` and `values.csv` | Hashes of 43 inputs and 2,832 printed values in the original reference list. The levels include row calculations, call records, program runs and aggregate checks. |
| `paired_reading.csv` | All 48 matched estimates for Tables S23 and S24, including four post hoc estimates. See [paired comparisons](docs/paired_reading.md). |
| `additional_exploratory.json` | R+MAu versus R for each wording and endpoint, formatted for the revised supplement. |
| `scripts/check_release.py --results` | Checks the complete baseline report and compares the 48 estimates with the separate [row recount](docs/reading_reference.csv). Those 48 overlap the baseline and must not be added to it. |
| `replay.json` and `rows/` | Agreement of replayed rows with stored results. The example above runs a subset only. |

The full CPU replay can take several hours. The [reproduction guide](docs/reproduction.md) covers worker limits, optional power flow, figure generation, tolerance and seeds. Fresh model inference, training and hardware measurements are outside the release.

## What the example shows

`demo` runs eight synthetic scenes through the library: normal operation, a proposal without evidence, a restricted action, a stand-down against the evidence, a malformed answer, a closure that the rules do not
support, a withdrawn approval, and a stop order. It is a demonstration and belongs to no reported sample.

```text
DEMO (synthetic input, not study data)
  normal operation                      gate closed; adviser: not consulted; not_consumed; executed: no_op
  proposal without evidence             gate closed; adviser: freeze_setpoint (confidence 0.95); not_consumed; executed: no_op
  restricted action                     gate open; adviser: isolate_inverter (confidence 0.99); escalated; executed: freeze_setpoint; sent for approval: isolate_inverter
  stand-down against evidence           gate open; adviser: no_op (confidence 0.9); substituted; executed: freeze_setpoint
  malformed adviser answer              gate open; adviser: unusable answer; unusable; executed: freeze_setpoint
  closure not supported by the rules    re-check refused (rule reading: transfer); order: check (SCADA-DATA)
  approval withdrawn before the effect  approval_once: 1 effect after the operator acted, evaluator says risk; full: 0 effects after the operator acted, evaluator says normal
  stop during a scheduled order         approval_once: 1 effect after the operator acted, evaluator says risk; full: 0 effects after the operator acted, evaluator says normal
  audit log: 24 records, hash chain valid
```

`outputs/demo/demo.json` identifies the input and records the decision and reason for each scene. Edit [examples/demo_input.json](examples/demo_input.json) and pass it with `--input` to try other cases.
[examples/library_use.py](examples/library_use.py) shows how to call the policy from Python.

## Names in the paper and in the code

| In the paper | In code and data | Meaning |
|---|---|---|
| Direct | `direct` | fixed map from the evidence class to one action: the rules of the original submission |
| Policy | `policy` | the action policy without a model |
| Policy+LLM | `policy_llm` | the same policy with the adviser |
| warning gate | suffix `_dupwarn` | a repeated payload raises a warning and does not open the gate |
| Policy, fixed order | `policy_class_order` | the fallback order of the evidence class instead of the predicted energy cost |
| Direct with a hold under denial of service; Direct on all implicated units | `direct_dos_hold`, `direct_all_implicated` | two extended maps of the supplement |
| N, H, L, V, I (actions) | `no_op`, `freeze_setpoint`, `throttle_ramp`, `request_ied_revalidation`, `isolate_inverter` | no new command, hold, ramp limit, re-validation, isolation |
| N, H, C, R, R<sub>c</sub>, R+M<sub>u</sub>, R+M, R+MA<sub>u</sub>, R+MA (arms) | `N`, `H`, `C`, `R`, `Rc`, `R+Mu`, `R+M`, `R+MAu`, `R+MA` | arms of the reading studies; [docs/methods.md](docs/methods.md) lists their parts |
| original wording, changed wording | `original`, `changed` | the two wordings of the third reading study |
| full layer; approval checked once, at the submission of an item; once, at the admission of the order | `full`, `approval_once`, `at_admission` | when the control layer checks an approval |
| evaluated version; repairs A, B, C | `as_evaluated`; `renewal`, `renewal_keys`, `renewal_keys_guard` | renewal of an approval that has ended |
| first, second, third gate sample | `S1-…`, `S2-…`, `S3-…` | identifiers of the configurations |


## Develop and test

```bash
python -m pip install ".[test]"
python -m pytest -q
python examples/library_use.py
python -m der_safeagent simulate configs/evaluated_end_of_approval.json --output outputs/expiry
python -m der_safeagent simulate configs/repaired_end_of_approval.json --output outputs/repair
```

The [contribution guide](CONTRIBUTING.md) explains how to preserve the study baseline when changing the software. [Security and data handling](SECURITY.md) covers private reports and appropriate inputs.

## Data, citation and licence

Feeder scenarios, work records and scripted histories are synthetic. The package also contains recorded model responses, measured timings and energy use, and derived results. See the [data dictionary](data/README.md). No utility operating records or human decisions were collected for these simulations.

[International Journal of Critical Infrastructure Protection (Under Review)]
 *DER-SafeAgent: Deterministic Action-Policy Enforcement for Language-Model-Assisted Incident Response in Distributed Energy Resources*. 
 Use [CITATION.cff](CITATION.cff) for the software authors and version. See [CHANGELOG.md](CHANGELOG.md) for the changes in this release.

The project uses [Apache License 2.0](LICENSE) for material authored by the project as specified in the scope note. Model weights, adapters, external libraries and feeder source files are excluded. See [third-party notices](THIRD_PARTY_NOTICES.md).
