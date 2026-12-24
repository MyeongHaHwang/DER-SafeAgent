# Contributing

Start from a clean environment using the [reference installation](docs/reproduction.md). Keep generated results under the ignored outputs directory.

## Before proposing changes

1. Describe the behaviour and the affected experiment. State whether the change affects the archived baseline or is a new experimental variant.
2. Add a small test with a synthetic input. Include a failure case where appropriate.
3. Run the checks below from the repository root. Choose a fresh output name if the directory already contains files.

```bash
python scripts/check_release.py
python -m pytest -q
python -m der_safeagent verify --output outputs/check
python scripts/check_release.py --results outputs/check
```

For changes to the runtime or control layer, also exercise the relevant replay in [the command guide](docs/reproduction.md). Record any intentionally changed outcome and give it a separate identifier. Preserve the evaluated versions, including documented defects. Changing a baseline row or checksum merely to make a test pass makes the historical experiment impossible to check.

Use only synthetic examples and material you have permission to distribute. Keep third-party feeder files, model weights, raw prompts, access tokens and utility data outside this repository. See [SECURITY.md](SECURITY.md) for private reports.
