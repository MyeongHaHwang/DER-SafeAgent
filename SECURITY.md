# Security and responsible use

This repository is a research simulator. It has no deployment interface, production authentication service or validated protection logic. Never connect it to physical equipment or an operational network.

Use trusted inputs and isolated working directories. OpenDSS feeder files are simulator instructions. Review their source and referenced files before running them. The provided hash checks detect accidental changes relative to the recorded files. They cannot establish who supplied a copy of the repository.

For defects that could expose private information or affect the safe handling of inputs, contact the maintainers through a private channel. If the repository offers private vulnerability reporting, use that option. Do not include operational traces, private messages, tokens, real infrastructure identifiers or access details in public issues. A synthetic example, package version, platform and expected behaviour are sufficient for an initial report.

The evaluated approval-expiry behaviour and its later repairs are described in [the limitations](docs/limitations.md). The repairs have only been tested on scripted inputs.
