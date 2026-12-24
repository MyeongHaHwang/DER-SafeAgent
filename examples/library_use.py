"""How to call the library directly: decisions of the action policy, and one exact paired test.

Run it from the repository root after the installation: python examples/library_use.py
"""
from der_safeagent.evaluation.stats import mcnemar_exact
from der_safeagent.runtime.policy import EvidenceState, Proposal, decide


def main() -> None:
    evidence = EvidenceState(gate_open=True, evidence_class="command_spoof", severity=0.73, targets=("INV_634",))
    for action in ("throttle_ramp", "isolate_inverter", "no_op", "reboot_feeder"):
        d = decide(evidence, Proposal(action=action, confidence=0.99))
        print(f"proposed: {action:<17} executed: {d.executed:<16} disposition: {d.disposition:<12} sent for approval: {d.escalation_action}")
    print(f"exact paired test, 82 pairs in favour and 43 against: p = {mcnemar_exact(82, 43):.6f}")


if __name__ == "__main__":
    main()
