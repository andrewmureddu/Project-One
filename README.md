# Project One (`cantor_autonomy`)

A zero-dependency Python framework and CLI for ultrametric tree inference, uncertainty-gated active exploration, Kesten–Stigum multi-agent delegation, lossless ontological alignment (`OWF-3`), and Byzantine-resilient multiscale Kalman–Parity Wavelet sieving (`KPWT` / `IKPWT` / `MAD-SM` / `M-STAR`).

## Architecture

```text
cantor_autonomy/
├── core/        # Pure-Python SPD/Cholesky/Schur/Jacobi linear algebra, RNG, exact normal/chi2 stats
├── spaces/      # Dyadic Cantor {0,1}^L Haar spectra & Primorial Z/P_L Z O(L) Kalman Sieve RG
├── control/     # Adaptive Cylinder-Gated Thompson Sampling (ACTS) + operator-norm variance budgets
├── cascades/    # QND & non-commuting symplectic cascades + Kesten-Stigum branching criticality
├── epistemic/   # Tamper-evident SHA-256 pre-registration ledger & audit scorecards
├── alignment/   # Room Orientation, Easement, OWF-3 lossless codec (<=60 tokens), P2P handshakes
└── sieve/       # Harmonic Schur RG, Moore-Penrose parity precision, KPWT/IKPWT, MAD-SM, M-STAR
```

See [docs/THEORY.md](docs/THEORY.md) for a concise reference of the governing equations and invariants.

## Installation

Requires Python 3.10+ with **zero external dependencies**.

```bash
git clone https://github.com/andrewmureddu/Project-One.git
cd Project-One
pip install -e .
```

Or run directly from the repository root without installing using `python3 -m cantor_autonomy.cli`.

## Quick Start

### CLI

```bash
# 1. Verify core mathematical invariants across all subsystems
python3 -m cantor_autonomy.cli selftest

# 2. Run pre-execution Room Orientation, Easement & OWF-3 Alignment
python3 -m cantor_autonomy.cli align --blowup 100.0 --branching 2 --drift 0.60
python3 -m cantor_autonomy.cli align --compact

# 3. Gate a multi-hop subagent delegation plan via Kesten-Stigum supercriticality
python3 -m cantor_autonomy.cli delegate \
  --role "Consensus Verifier" \
  --prompt "Verify shell invariants on depth-5 cascade" \
  --depth 5 --branching 3 --g 0.80 --drift 0.60

# 4. Run bottom-up KPWT triangular peeling on a faulted cascade tree
python3 -m cantor_autonomy.cli sieve --b 3 --depth 2 --fault-relay 1 --fault-leaf 4
```

### Python API

```python
from cantor_autonomy import (
    KalmanParityWaveletTransform,
    MSTARConfig,
    MSTARController,
    RoomAlignmentProtocol,
    OWF3Codec,
)

# Pre-execution Room Easement & OWF-3 compression
perception, easement = RoomAlignmentProtocol.quantify_primorial_room(
    prior_v=(500.0, 300.0, 200.0, 150.0, 0.70),
    requested_branching_b=2,
    drift_lambda=0.60,
)
event = RoomAlignmentProtocol.execute_alignment_event(perception, easement)
print(event.to_compact_block())
decoded = OWF3Codec.decode_sigil(event.ontological_sigil)

# Exact O(b^L) Forward KPWT, Top-Down IKPWT, and Bottom-Up Triangular Peeling
kpwt = KalmanParityWaveletTransform(b=3, g=0.80, lam=0.60)
analysis = kpwt.analyze(leaf_observations=[1.0] * 9, leaf_resistances=[0.2] * 9)
reconstructed = kpwt.synthesize(analysis)
```

## Testing

```bash
python3 -m unittest discover -s tests -v
```
