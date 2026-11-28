"""Cryptographic SHA-256 Pre-Registration Protocol and Diagnostic Falsification Analyzer.

Implements the epistemic protocol of Papers I and II:
1. Formulate quantitative predictions and falsification thresholds before running verification.
2. Freeze the canonical specification and compute a tamper-evident SHA-256 commitment.
3. Evaluate empirical and symbolic results into canonical verdicts:
   - HOLDS: All registered quantitative clauses and tolerances pass unconditionally.
   - SPLIT: Primary qualitative/structural claim holds, but secondary sub-clause splits across regimes.
   - SNAPPED: Qualitative effect holds, but an unexpected conservation/saturation ceiling snaps the bound.
   - KILLED: Pre-registered heuristic/ansatz is falsified, exposing a deeper exact conservation or cancellation law.
   - DRAG: Exact symbolic formula holds to machine precision, with a pre-registration constant conversion slip.
4. Synthesize formal post-falsification theorems from SNAPPED and KILLED diagnostics.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from typing import Callable, Dict, List, Optional, Any


class Verdict(str, Enum):
    HOLDS = "HOLDS"
    SPLIT = "SPLIT"
    SNAPPED = "SNAPPED"
    KILLED = "KILLED"
    DRAG = "DRAG"


@dataclass(frozen=True)
class PredictionSpec:
    """Immutable pre-registered prediction specification."""

    pred_id: str
    batch: str
    domain: str
    claim: str
    quantitative_threshold: str
    falsification_criterion: str


@dataclass
class AuditRecord:
    """Evaluated outcome of a pre-registered prediction."""

    spec: PredictionSpec
    verdict: Verdict
    measured_summary: str
    metrics: Dict[str, Any]
    diagnostic_theorem: Optional[str] = None


class PreRegistrationLedger:
    """Manages cryptographic SHA-256 pre-registration commitments and post-execution audit scorecards."""

    def __init__(self, protocol_name: str, reference_sha256: Optional[str] = None) -> None:
        self.protocol_name = protocol_name
        self.reference_sha256 = reference_sha256
        self.specs: List[PredictionSpec] = []
        self.frozen_at: Optional[str] = None
        self.commitment_sha256: Optional[str] = None
        self.canonical_payload: Optional[str] = None
        self.audit_records: List[AuditRecord] = []

    def register(self, spec: PredictionSpec) -> None:
        if self.commitment_sha256 is not None:
            raise RuntimeError("Cannot register new predictions after ledger has been cryptographically frozen.")
        self.specs.append(spec)

    def freeze(self, timestamp_iso: Optional[str] = None) -> str:
        """Freeze all registered predictions and compute canonical SHA-256 fingerprint."""
        if self.commitment_sha256 is not None:
            return self.commitment_sha256
        self.frozen_at = timestamp_iso or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        payload_obj = {
            "protocol_name": self.protocol_name,
            "reference_sha256": self.reference_sha256,
            "predictions": [asdict(s) for s in self.specs],
        }
        self.canonical_payload = json.dumps(payload_obj, sort_keys=True, indent=2)
        self.commitment_sha256 = hashlib.sha256(self.canonical_payload.encode("utf-8")).hexdigest()
        return self.commitment_sha256

    def verify_integrity(self) -> bool:
        """Verify that the frozen specification matches its SHA-256 hash."""
        if self.canonical_payload is None or self.commitment_sha256 is None:
            return False
        recomputed = hashlib.sha256(self.canonical_payload.encode("utf-8")).hexdigest()
        return recomputed == self.commitment_sha256

    def record_audit(
        self,
        pred_id: str,
        verdict: Verdict,
        measured_summary: str,
        metrics: Dict[str, Any],
        diagnostic_theorem: Optional[str] = None,
    ) -> AuditRecord:
        if self.commitment_sha256 is None:
            raise RuntimeError("Ledger must be frozen via freeze() before recording experimental audits.")
        spec = next((s for s in self.specs if s.pred_id == pred_id), None)
        if spec is None:
            raise KeyError(f"Prediction ID {pred_id} not found in frozen ledger.")
        rec = AuditRecord(
            spec=spec,
            verdict=verdict,
            measured_summary=measured_summary,
            metrics=metrics,
            diagnostic_theorem=diagnostic_theorem,
        )
        self.audit_records.append(rec)
        return rec

    def to_markdown_scorecard(self) -> str:
        """Render the complete audit scorecard as a GitHub-flavored Markdown table."""
        lines = [
            f"### Pre-Registration Audit Scorecard: `{self.protocol_name}`",
            f"- **Cryptographic Commitment (SHA-256):** `{self.commitment_sha256}`",
        ]
        if self.reference_sha256:
            lines.append(f"- **Paper Reference Commitment:** `{self.reference_sha256}`")
        lines.append(f"- **Integrity Verified:** `{self.verify_integrity()}`")
        lines.append("")
        lines.append("| ID | Batch / Domain | Pre-Registered Claim | Verdict | Empirical / Analytical Outcome |")
        lines.append("| :--- | :--- | :--- | :---: | :--- |")
        for rec in self.audit_records:
            lines.append(
                f"| **{rec.spec.pred_id}** | {rec.spec.batch} · {rec.spec.domain} | "
                f"{rec.spec.claim} | **{rec.verdict.value}** | {rec.measured_summary} |"
            )

        diagnostics = [r for r in self.audit_records if r.diagnostic_theorem]
        if diagnostics:
            lines.append("")
            lines.append("#### Diagnostic Falsification -> Exact Theorem Syntheses")
            for r in diagnostics:
                lines.append(f"- **{r.spec.pred_id} ({r.verdict.value}):** {r.diagnostic_theorem}")
        return "\n".join(lines)
