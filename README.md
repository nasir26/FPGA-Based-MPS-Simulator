# FPGA-Based Matrix Product State (MPS) Simulator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

FPGA-accelerated quantum circuit simulator using Matrix Product States (MPS),
enabling simulation of 500+ qubit circuits with bounded entanglement on Xilinx Alveo.

**Author**: Nasir Ali — Centre for Development of Advanced Computing (C-DAC), Noida

## Overview

Unlike statevector simulators whose memory scales as $2^n$, MPS simulators represent
the quantum state as a chain of tensors. For circuits with limited entanglement (low
bond dimension $\chi$), MPS can reach thousands of qubits efficiently.

## Architecture

```
Xilinx Alveo U55C
  ├── HBM2: site tensors stored in HBM banks
  ├── SVD engine: truncated SVD in FPGA logic (bond dim ≤ χ_max)
  ├── Gate application: single-site update (O(χ²·d²))
  │                     two-site update with SVD (O(χ³·d⁴))
  └── Host: orchestrates sweep order, collects expectation values
```

## Supported Operations

- All single-qubit gates (H, X, Y, Z, S, T, Rx, Ry, Rz, P, U3)
- Two-qubit gates (CX, CZ, CP, SWAP)
- Bond dimension up to χ = 512 (configurable)
- Measurement in Z-basis with sampling

## Requirements

- XRT 2.16+, Python 3.8+, NumPy

## Usage

```python
from fpga_mps import FPGAMPSSim

sim = FPGAMPSSim(max_bond_dim=128)
qc  = build_qft(n=100)        # 100-qubit QFT
res = sim.run(qc)
print(res.entropy_profile())   # entanglement entropy per cut
```

---

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{nasirali_fpga_based_mps_simul,
  author    = {Nasir Ali},
  title     = {FPGA Based MPS Simulator},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/nasir26/FPGA-Based-MPS-Simulator},
  note      = {Centre for Development of Advanced Computing (C-DAC), Noida, India}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.\
© 2026 Nasir Ali, C-DAC Noida. All rights reserved.
