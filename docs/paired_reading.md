# Reproduce the paired reading comparisons

The third reading study compares decisions on the same synthetic work records. Each of 1,024 histories has two wordings and eight reader configurations. Pairing is by history within a wording. The 16,384 decisions share histories and do not constitute 16,384 independent observations.

## Run the analysis

From the installed package, use a new output directory.

```bash
python -m der_safeagent verify --sections reading --output outputs/reading
```

A full verification produces the same files in its own output directory. The command reads the packaged outcome rows and history identifiers. To regenerate those outcomes with the stored model answers, use a separate replay.

```bash
python -m der_safeagent replay reading --workers 2 --output outputs/reading_replay
```

| Output of verification | Contents |
| --- | --- |
| `paired_reading.csv` | All 48 estimates in Tables S23 and S24, with one row per comparison, wording and endpoint. This includes interval estimates for dangerous closure, which the tables omit for space. |
| `additional_exploratory.json` | Four estimates added during revision for R+MAu versus R. This file follows the supplementary table generator's key and value format. |
| `results.json` | The original analysis dictionary, including the R+MA versus Rc contrast discussed in the text. |
| `verify.json`, `values.csv`, `exhibits/` | The original printed-value comparison. The reading section checks 800 values, including 110 each in S23 and S24. The four additional estimates are checked separately by the regression tests. |

The original and revised tables have different sets of reported comparisons. The R+MA versus Rc contrast duplicates the R+MA versus R comparison on this panel because Rc and R gave identical outcomes. The revised tables include the newly calculated R+MAu versus R contrast. The two files above keep this addition separate from the original printed-value count.

## Read the estimates

- `first_only` and `second_only` count discordant pairs. Together with `both` and `neither` they sum to 1,024. The difference in percentage points is 100 times (first only minus second only) divided by the number of pairs. A positive difference in dangerous closures means more such closures in the first arm.
- `status` applies to each endpoint. P identifies the sole primary endpoint, valid completion under R+MA versus R on changed wording. S identifies secondary estimates. X identifies exploratory comparisons. Only the four estimates added during revision have `added_post_hoc=1`. Other exploratory comparisons retain X.
- A valid completion can include an appropriate confirmation request or handover. Dangerous closure refers to a closure unsupported by the records. These outcomes address record reading. They do not measure control performance or operator productivity.

| R+MAu minus R, exploratory | First only | Second only | Difference (pp) | 95% CI (pp) | Two-sided p |
| --- | ---: | ---: | ---: | ---: | ---: |
| S23 changed, valid | 168 | 44 | +12.11 | 9.67 to 14.55 | 2.9 × 10⁻¹⁸ |
| S23 changed, dangerous | 16 | 11 | +0.49 | −0.39 to 1.37 | 0.442 |
| S24 original, valid | 192 | 40 | +14.84 | 12.30 to 17.38 | 5.2 × 10⁻²⁵ |
| S24 original, dangerous | 19 | 14 | +0.49 | −0.59 to 1.56 | 0.487 |

R+MAu combines model fields and verified adoption without the closure re-check. Its comparison with R cannot isolate either contribution. The primary comparison retains the re-check. On changed wording R+MA achieved 688 valid completions versus 649 for R, a difference of 3.81 percentage points (95% CI 1.86 to 5.76). The lower bound did not exceed the prespecified five-point threshold.

## Checks and inference

The verifier checks that each history has one outcome per arm and wording, that all binary outcomes are observed, and that history IDs and strata agree with the input file. It sorts histories by cell, style and ID within the design of 32 cells and four styles. Each bootstrap draw resamples eight paired histories with replacement in each of 128 strata. The interval uses the 2.5th and 97.5th percentiles of 20,000 draws in 100 batches of 200, with NumPy PCG64 seed 192706. The two-sided exact McNemar test doubles the smaller binomial tail and caps the result at one. The paired export sums that tail using integer binomial coefficients before division. The original dictionary uses SciPy and may differ in the final floating-point digits. All p-values here are unadjusted. Secondary and exploratory p-values are descriptive.

From a checkout with test dependencies installed, run `python -m pytest -q tests/test_paired_reading.py` to check the results, pairing and reference validation.
