#!/usr/bin/env python3
"""
Comprehensive Test Suite for FPGA MPS Quantum Simulator
========================================================

Tests correctness, bond dimension behavior, full gate coverage,
scaling to large qubit counts, parallelism, and edge cases.

Can run without FPGA hardware (uses CPU MPS engine).

Author: Nasir Ali, C-DAC Noida
Date: February 2026
"""

import time
import sys
import numpy as np
from qiskit import QuantumCircuit
from fpga_mps_simulator import (
    FPGAMPSSimulator, MPSState, execute_circuit_mps,
    _build_single_gate, _build_two_qubit_gate, _decompose_ccx
)

# ============================================================================
# Config
# ============================================================================

SHOTS = 4096
CHI_MAX = 64
SVD_CUTOFF = 1e-10
FIDELITY = 0.90
NUM_TIMING_RUNS = 3

passed_tests = 0
failed_tests = 0
total_tests = 0


def check(condition, label):
    global passed_tests, failed_tests, total_tests
    total_tests += 1
    if condition:
        passed_tests += 1
        print(f"  ✓ PASS: {label}")
    else:
        failed_tests += 1
        print(f"  ✗ FAIL: {label}")
    return condition


def header(title):
    print(f"\n{'='*70}\n  {title}\n{'='*70}")


def top_n(counts, n=5):
    return sorted(counts.items(), key=lambda x: -x[1])[:n]


# ============================================================================
# TEST 1: Basic MPS State Initialization
# ============================================================================

def test_01_mps_initialization():
    header("TEST 01: MPS State Initialization")
    for n in [1, 5, 10, 20, 50]:
        mps = MPSState(n, chi_max=CHI_MAX)
        check(len(mps.tensors) == n, f"{n}-qubit MPS has {n} tensors")
        check(mps.tensors[0].shape == (1, 2, 1), f"{n}-qubit: tensor[0] shape = (1,2,1)")
        check(mps.get_max_bond_dim() == 1, f"{n}-qubit: initial chi = 1")
        if n <= 25:
            probs = mps.get_probabilities()
            check(abs(probs[0] - 1.0) < 1e-6, f"{n}-qubit: P(|0...0>) = 1.0")


# ============================================================================
# TEST 2: Single-Qubit Gate Correctness
# ============================================================================

def test_02_single_qubit_gates():
    header("TEST 02: Single-Qubit Gate Correctness")

    # X gate: |0> -> |1>
    qc = QuantumCircuit(3, 3)
    qc.x(1)
    qc.measure_all()
    counts, mps, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('010', 0) / SHOTS > FIDELITY, "X gate: |010> dominant")

    # H gate: |0> -> equal superposition
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    p0 = counts.get('0', 0) / SHOTS
    p1 = counts.get('1', 0) / SHOTS
    check(abs(p0 - 0.5) < 0.05 and abs(p1 - 0.5) < 0.05, f"H gate: P(0)={p0:.3f}, P(1)={p1:.3f}")

    # Z gate: phase only, no measurement change from |0>
    qc = QuantumCircuit(1, 1)
    qc.z(0)
    qc.measure(0, 0)
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('0', 0) / SHOTS > FIDELITY, "Z gate: |0> unchanged")

    # Y gate: |0> -> i|1>
    qc = QuantumCircuit(1, 1)
    qc.y(0)
    qc.measure(0, 0)
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('1', 0) / SHOTS > FIDELITY, "Y gate: |1> dominant")

    # S, T, RX, RY, RZ
    for gate_name in ['s', 'sdg', 't', 'tdg']:
        qc = QuantumCircuit(1, 1)
        getattr(qc, gate_name)(0)
        qc.measure(0, 0)
        counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
        check(counts.get('0', 0) / SHOTS > FIDELITY, f"{gate_name.upper()} on |0>: stays |0>")

    # RX(pi) = X
    qc = QuantumCircuit(1, 1)
    qc.rx(np.pi, 0)
    qc.measure(0, 0)
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('1', 0) / SHOTS > FIDELITY, "RX(pi): |0> -> |1>")

    # RY(pi) flips
    qc = QuantumCircuit(1, 1)
    qc.ry(np.pi, 0)
    qc.measure(0, 0)
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('1', 0) / SHOTS > FIDELITY, "RY(pi): |0> -> |1>")

    # H.H = I
    qc = QuantumCircuit(1, 1)
    qc.h(0); qc.h(0)
    qc.measure(0, 0)
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('0', 0) / SHOTS > FIDELITY, "H·H = I: stays |0>")


# ============================================================================
# TEST 3: Two-Qubit Gate Correctness
# ============================================================================

def test_03_two_qubit_gates():
    header("TEST 03: Two-Qubit Gate Correctness")

    # CX: |10> -> |11>
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.cx(0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('11', 0) / SHOTS > FIDELITY, "CX: |10> -> |11>")

    # CZ: phase gate, |11> -> -|11> (no measurement change from |10>)
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.cz(0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('01', 0) / SHOTS > FIDELITY, "CZ: |10> stays |10>")

    # SWAP: |10> -> |01>
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.swap(0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('10', 0) / SHOTS > FIDELITY, "SWAP: |10> -> |01>")

    # CH: control H
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.ch(0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    p10 = counts.get('01', 0) / SHOTS
    p11 = counts.get('11', 0) / SHOTS
    check(abs(p10 - 0.5) < 0.06 and abs(p11 - 0.5) < 0.06,
          f"CH: |10> -> |10>+|11> superposition ({p10:.3f}, {p11:.3f})")

    # CY
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.cy(0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('11', 0) / SHOTS > FIDELITY, "CY: |10> -> i|11> (measured as |11>)")


# ============================================================================
# TEST 4: Bell State / Entanglement
# ============================================================================

def test_04_bell_state():
    header("TEST 04: Bell State & Entanglement")

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    counts, mps, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)

    p00 = counts.get('00', 0) / SHOTS
    p11 = counts.get('11', 0) / SHOTS
    check(abs(p00 - 0.5) < 0.05 and abs(p11 - 0.5) < 0.05,
          f"Bell state: P(00)={p00:.3f}, P(11)={p11:.3f}")
    check(mps.get_max_bond_dim() == 2, f"Bell: chi = {mps.get_max_bond_dim()} (expected 2)")


# ============================================================================
# TEST 5: GHZ State
# ============================================================================

def test_05_ghz():
    header("TEST 05: GHZ State")
    for n in [4, 8, 16]:
        qc = QuantumCircuit(n, n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        qc.measure(range(n), range(n))
        counts, mps, t = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
        all_0 = '0' * n
        all_1 = '1' * n
        p = (counts.get(all_0, 0) + counts.get(all_1, 0)) / SHOTS
        check(p > FIDELITY, f"GHZ-{n}: P(|0..0>+|1..1>) = {p:.3f}, chi={mps.get_max_bond_dim()}, t={t:.3f}s")


# ============================================================================
# TEST 6: Bond Dimension Growth
# ============================================================================

def test_06_bond_dimension_growth():
    header("TEST 06: Bond Dimension Growth & Truncation")

    # Deep entangling circuit should grow bond dimensions
    n = 10
    qc = QuantumCircuit(n, n)
    for layer in range(5):
        for i in range(n):
            qc.h(i)
        offset = layer % 2
        for i in range(offset, n - 1, 2):
            qc.cx(i, i + 1)
    qc.measure(range(n), range(n))

    for chi in [4, 16, 64]:
        counts, mps, t = execute_circuit_mps(qc, SHOTS, chi, SVD_CUTOFF)
        max_chi = mps.get_max_bond_dim()
        check(max_chi <= chi, f"chi_max={chi}: actual max_chi={max_chi} <= {chi}")
        check(len(counts) > 1, f"chi_max={chi}: {len(counts)} outcomes, t={t:.3f}s")


# ============================================================================
# TEST 7: Non-Adjacent Two-Qubit Gates (SWAP Routing)
# ============================================================================

def test_07_non_adjacent_gates():
    header("TEST 07: Non-Adjacent Two-Qubit Gates (SWAP Routing)")

    # CX between qubits 0 and 4 (distance = 4)
    qc = QuantumCircuit(5, 5)
    qc.x(0)
    qc.cx(0, 4)
    qc.measure(range(5), range(5))
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    expected = '10001'
    check(counts.get(expected, 0) / SHOTS > FIDELITY,
          f"CX(0,4): |10000> -> |{expected}>, got top={top_n(counts,1)}")

    # CX reverse direction
    qc = QuantumCircuit(5, 5)
    qc.x(4)
    qc.cx(4, 0)
    qc.measure(range(5), range(5))
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    expected = '10001'
    check(counts.get(expected, 0) / SHOTS > FIDELITY,
          f"CX(4,0): |00001> -> |{expected}>, got top={top_n(counts,1)}")


# ============================================================================
# TEST 8: Toffoli (CCX) Decomposition
# ============================================================================

def test_08_toffoli():
    header("TEST 08: Toffoli (CCX) Gate Decomposition")

    qc = QuantumCircuit(3, 3)
    qc.x(0); qc.x(1)
    qc.ccx(0, 1, 2)
    qc.measure(range(3), range(3))
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('111', 0) / SHOTS > FIDELITY, "CCX: |110> -> |111>")

    # CCX with control not set
    qc = QuantumCircuit(3, 3)
    qc.x(0)
    qc.ccx(0, 1, 2)
    qc.measure(range(3), range(3))
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('001', 0) / SHOTS > FIDELITY, "CCX: |100> -> |100> (ctrl2=0)")


# ============================================================================
# TEST 9: Parameterized Gates
# ============================================================================

def test_09_parameterized_gates():
    header("TEST 09: Parameterized Gates (RX, RY, RZ, CP, CRX, CRY, CRZ)")

    # RZ sweep
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.rz(np.pi / 3, 0)
    qc.h(0)
    qc.measure(0, 0)
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(len(counts) > 0, f"RZ(pi/3): {len(counts)} outcomes")

    # CP (controlled-phase)
    qc = QuantumCircuit(2, 2)
    qc.h(0); qc.h(1)
    qc.cp(np.pi / 2, 0, 1)
    qc.h(0); qc.h(1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(len(counts) > 0, f"CP(pi/2): {len(counts)} outcomes")

    # CRX
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.crx(np.pi, 0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('11', 0) / SHOTS > FIDELITY, "CRX(pi): |10> -> |11>")

    # CRY
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.cry(np.pi, 0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('11', 0) / SHOTS > FIDELITY, "CRY(pi): |10> -> |11>")

    # CRZ (phase-only, no population change)
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.crz(np.pi, 0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('01', 0) / SHOTS > FIDELITY, "CRZ(pi): |10> phase only -> |10>")


# ============================================================================
# TEST 10: Exotic Two-Qubit Gates (iSWAP, ECR, RXX, RYY, RZZ)
# ============================================================================

def test_10_exotic_gates():
    header("TEST 10: Exotic Two-Qubit Gates")

    # iSWAP: |10> -> i|01>
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.iswap(0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('10', 0) / SHOTS > FIDELITY, f"iSWAP: |10> -> i|01> = |01> meas")

    # RXX(pi/2)
    qc = QuantumCircuit(2, 2)
    qc.rxx(np.pi / 2, 0, 1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(len(counts) > 0, f"RXX(pi/2): {len(counts)} outcomes")

    # RZZ(pi) on |++> should create entanglement
    qc = QuantumCircuit(2, 2)
    qc.h(0); qc.h(1)
    qc.rzz(np.pi, 0, 1)
    qc.h(0); qc.h(1)
    qc.measure_all()
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(len(counts) > 0, f"RZZ(pi): {len(counts)} outcomes")


# ============================================================================
# TEST 11: Statevector Reconstruction (small systems)
# ============================================================================

def test_11_statevector():
    header("TEST 11: Statevector Reconstruction")

    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure(range(3), range(3))
    _, mps, _ = execute_circuit_mps(qc, 1, CHI_MAX, SVD_CUTOFF)
    sv = mps.get_statevector()
    check(sv is not None, "Statevector accessible for 3 qubits")
    check(abs(np.linalg.norm(sv) - 1.0) < 0.01, f"SV norm = {np.linalg.norm(sv):.6f}")

    # Check GHZ amplitudes
    p000 = abs(sv[0]) ** 2
    p111 = abs(sv[7]) ** 2
    check(abs(p000 - 0.5) < 0.05, f"GHZ-3 sv: P(000)={p000:.4f}")
    check(abs(p111 - 0.5) < 0.05, f"GHZ-3 sv: P(111)={p111:.4f}")


# ============================================================================
# TEST 12: MPS for Product States (chi should stay 1)
# ============================================================================

def test_12_product_states():
    header("TEST 12: Product States (chi = 1)")

    # Only single-qubit gates → no entanglement → chi = 1
    qc = QuantumCircuit(20, 20)
    for i in range(20):
        qc.h(i)
    qc.measure(range(20), range(20))
    _, mps, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(mps.get_max_bond_dim() == 1, f"All-H: chi = {mps.get_max_bond_dim()} (expect 1)")

    # X on alternating qubits
    qc = QuantumCircuit(20, 20)
    for i in range(0, 20, 2):
        qc.x(i)
    qc.measure(range(20), range(20))
    counts, mps, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(mps.get_max_bond_dim() == 1, f"Alternating X: chi = {mps.get_max_bond_dim()} (expect 1)")


# ============================================================================
# TEST 13: Scaling to Large Qubit Counts
# ============================================================================

def test_13_scaling():
    header("TEST 13: Scaling to Large Qubit Counts")

    for n in [30, 50, 80]:
        qc = QuantumCircuit(n, n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        qc.measure(range(n), range(n))

        start = time.time()
        counts, mps, exec_time = execute_circuit_mps(qc, 1024, 32, SVD_CUTOFF)
        t = time.time() - start

        all_0 = '0' * n
        all_1 = '1' * n
        p_ghz = (counts.get(all_0, 0) + counts.get(all_1, 0)) / 1024
        check(p_ghz > FIDELITY,
              f"GHZ-{n}: P(GHZ)={p_ghz:.3f}, chi={mps.get_max_bond_dim()}, t={t:.2f}s")


# ============================================================================
# TEST 14: QFT-like Circuit
# ============================================================================

def test_14_qft():
    header("TEST 14: QFT-like Circuit (controlled phases)")

    n = 8
    qc = QuantumCircuit(n, n)
    for i in range(n):
        qc.h(i)
        for j in range(i + 1, n):
            qc.cp(np.pi / (2 ** (j - i)), i, j)
    qc.measure(range(n), range(n))

    counts, mps, t = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(len(counts) > 10, f"QFT-{n}: {len(counts)} outcomes, chi={mps.get_max_bond_dim()}, t={t:.2f}s")


# ============================================================================
# TEST 15: VQE Ansatz (RY + CX layers)
# ============================================================================

def test_15_vqe_ansatz():
    header("TEST 15: VQE Hardware-Efficient Ansatz")

    n = 10
    qc = QuantumCircuit(n, n)
    rng = np.random.default_rng(42)

    for layer in range(3):
        for i in range(n):
            qc.ry(rng.uniform(0, 2 * np.pi), i)
        for i in range(0, n - 1, 2):
            qc.cx(i, i + 1)
        for i in range(1, n - 1, 2):
            qc.cx(i, i + 1)
    qc.measure(range(n), range(n))

    counts, mps, t = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(len(counts) > 1, f"VQE-{n}: {len(counts)} outcomes, chi={mps.get_max_bond_dim()}, t={t:.2f}s")


# ============================================================================
# TEST 16: QAOA-like Circuit
# ============================================================================

def test_16_qaoa():
    header("TEST 16: QAOA-like Circuit")

    n = 8
    qc = QuantumCircuit(n, n)
    # Initial superposition
    for i in range(n):
        qc.h(i)
    # Problem unitary: ZZ interactions
    gamma = 0.5
    for i in range(n - 1):
        qc.rzz(2 * gamma, i, i + 1)
    # Mixer unitary
    beta = 0.3
    for i in range(n):
        qc.rx(2 * beta, i)
    qc.measure(range(n), range(n))

    counts, mps, t = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(len(counts) > 1, f"QAOA-{n}: {len(counts)} outcomes, chi={mps.get_max_bond_dim()}, t={t:.2f}s")


# ============================================================================
# TEST 17: Deterministic Circuits
# ============================================================================

def test_17_deterministic():
    header("TEST 17: Deterministic Circuit Outputs")

    # |0> with no gates -> all zeros
    n = 10
    qc = QuantumCircuit(n, n)
    qc.measure(range(n), range(n))
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('0' * n, 0) / SHOTS > FIDELITY, "No gates: all zeros")

    # X on all -> all ones
    qc = QuantumCircuit(n, n)
    for i in range(n):
        qc.x(i)
    qc.measure(range(n), range(n))
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('1' * n, 0) / SHOTS > FIDELITY, "X-all: all ones")

    # X then X = identity
    qc = QuantumCircuit(n, n)
    for i in range(n):
        qc.x(i)
    for i in range(n):
        qc.x(i)
    qc.measure(range(n), range(n))
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('0' * n, 0) / SHOTS > FIDELITY, "X·X = I: all zeros")


# ============================================================================
# TEST 18: Parallel Execution (Multi-circuit batch)
# ============================================================================

def test_18_parallel_batch():
    header("TEST 18: Parallel Circuit Batch Execution")

    sim = FPGAMPSSimulator(chi_max=CHI_MAX, num_devices=4)

    circuits = []
    for n in [5, 8, 10, 12]:
        qc = QuantumCircuit(n, n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        qc.measure(range(n), range(n))
        qc.name = f"GHZ-{n}"
        circuits.append(qc)

    start = time.time()
    results = sim.run(circuits, shots=SHOTS)
    batch_time = time.time() - start

    for i, qc in enumerate(circuits):
        counts = results.get_counts(i)
        n = qc.num_qubits
        p = (counts.get('0' * n, 0) + counts.get('1' * n, 0)) / SHOTS
        check(p > FIDELITY, f"Batch [{qc.name}]: P(GHZ)={p:.3f}")

    print(f"  Batch time: {batch_time:.3f}s for {len(circuits)} circuits")
    sim.shutdown()


# ============================================================================
# TEST 19: Simulator Interface (run, get_counts, get_statevector, etc.)
# ============================================================================

def test_19_interface():
    header("TEST 19: Simulator Interface")

    sim = FPGAMPSSimulator(chi_max=CHI_MAX, num_devices=1)

    qc = QuantumCircuit(4, 4)
    qc.h(0); qc.cx(0, 1); qc.cx(1, 2); qc.cx(2, 3)
    qc.measure(range(4), range(4))

    results = sim.run(qc, shots=SHOTS)
    check(results.success(), "results.success() = True")
    check(len(results) == 1, "len(results) == 1")

    counts = results.get_counts(0)
    check(isinstance(counts, dict), "get_counts returns dict")
    check(sum(counts.values()) == SHOTS, f"Total shots = {sum(counts.values())}")

    bond_dims = results.get_bond_dimensions(0)
    check(isinstance(bond_dims, list), f"Bond dims: {bond_dims}")

    sv = results.get_statevector(0)
    if sv is not None:
        check(abs(np.linalg.norm(sv) - 1.0) < 0.01, f"SV norm = {np.linalg.norm(sv):.4f}")

    t = results.get_execution_time(0)
    check(t > 0, f"Execution time = {t:.4f}s")

    sim.shutdown()


# ============================================================================
# TEST 20: SVD Truncation Accuracy
# ============================================================================

def test_20_svd_truncation_accuracy():
    header("TEST 20: SVD Truncation Accuracy")

    n = 8
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure(range(n), range(n))

    # Compare different chi_max values
    all_0 = '0' * n
    all_1 = '1' * n

    for chi in [2, 4, 8, 32]:
        counts, mps, t = execute_circuit_mps(qc, SHOTS, chi, SVD_CUTOFF)
        p = (counts.get(all_0, 0) + counts.get(all_1, 0)) / SHOTS
        actual_chi = mps.get_max_bond_dim()
        check(p > 0.85 if chi >= 2 else True,
              f"GHZ-{n} chi_max={chi}: P(GHZ)={p:.3f}, actual_chi={actual_chi}")


# ============================================================================
# TEST 21: Gate Matrix Unitarity
# ============================================================================

def test_21_gate_unitarity():
    header("TEST 21: Gate Matrix Unitarity Verification")

    single_gates = ['h', 'x', 'y', 'z', 's', 'sdg', 't', 'tdg', 'sx', 'sxdg']
    for name in single_gates:
        g = _build_single_gate(name)
        product = g @ g.conj().T
        check(np.allclose(product, np.eye(2), atol=1e-5), f"{name.upper()}: U·U† = I")

    param_gates = [('rx', [np.pi / 3]), ('ry', [np.pi / 4]), ('rz', [np.pi / 5])]
    for name, params in param_gates:
        g = _build_single_gate(name, params)
        product = g @ g.conj().T
        check(np.allclose(product, np.eye(2), atol=1e-5), f"{name.upper()}({params[0]:.2f}): U·U† = I")

    two_q_gates = ['cx', 'cy', 'cz', 'ch', 'swap', 'iswap', 'csx', 'dcx']
    for name in two_q_gates:
        g = _build_two_qubit_gate(name)
        product = g @ g.conj().T
        check(np.allclose(product, np.eye(4), atol=1e-5), f"{name.upper()}: U·U† = I")

    param_two_q = [('cp', [np.pi / 3]), ('crx', [np.pi / 4]), ('rxx', [0.5]),
                   ('ryy', [0.7]), ('rzz', [0.3])]
    for name, params in param_two_q:
        g = _build_two_qubit_gate(name, params)
        product = g @ g.conj().T
        check(np.allclose(product, np.eye(4), atol=1e-5),
              f"{name.upper()}({params[0]:.2f}): U·U† = I")


# ============================================================================
# TEST 22: Large Circuit Stress Test
# ============================================================================

def test_22_stress():
    header("TEST 22: Stress Test (large qubit + deep circuit)")

    n = 40
    depth = 10
    rng = np.random.default_rng(123)

    qc = QuantumCircuit(n, n)
    for _ in range(depth):
        for i in range(n):
            qc.ry(rng.uniform(0, 2 * np.pi), i)
        for i in range(0, n - 1, 2):
            qc.cx(i, i + 1)
    qc.measure(range(n), range(n))

    start = time.time()
    counts, mps, exec_time = execute_circuit_mps(qc, 512, 32, SVD_CUTOFF)
    total = time.time() - start

    check(len(counts) > 0, f"{n}q depth-{depth}: {len(counts)} outcomes, "
          f"chi={mps.get_max_bond_dim()}, t={total:.2f}s")


# ============================================================================
# TEST 23: Repeated Execution Consistency
# ============================================================================

def test_23_consistency():
    header("TEST 23: Repeated Execution Consistency")

    qc = QuantumCircuit(6, 6)
    qc.h(0)
    for i in range(5):
        qc.cx(i, i + 1)
    qc.measure(range(6), range(6))

    all_0 = '000000'
    all_1 = '111111'
    fracs = []
    for _ in range(5):
        counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
        p = (counts.get(all_0, 0) + counts.get(all_1, 0)) / SHOTS
        fracs.append(p)

    mean_p = np.mean(fracs)
    std_p = np.std(fracs)
    check(mean_p > FIDELITY and std_p < 0.05,
          f"GHZ-6 repeated: mean P(GHZ)={mean_p:.4f} ± {std_p:.4f}")


# ============================================================================
# TEST 24: Edge Cases
# ============================================================================

def test_24_edge_cases():
    header("TEST 24: Edge Cases")

    # Single qubit circuit
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(len(counts) == 2, "1-qubit H: 2 outcomes")

    # Circuit with no gates
    qc = QuantumCircuit(5, 5)
    qc.measure(range(5), range(5))
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    check(counts.get('00000', 0) == SHOTS, "No gates: all |00000>")

    # Circuit with barriers (should be ignored)
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.cx(1, 2)
    qc.measure(range(3), range(3))
    counts, _, _ = execute_circuit_mps(qc, SHOTS, CHI_MAX, SVD_CUTOFF)
    p = (counts.get('000', 0) + counts.get('111', 0)) / SHOTS
    check(p > FIDELITY, f"Barriers ignored: GHZ-3 P={p:.3f}")

    # Very high chi_max (no truncation needed for small circuit)
    qc = QuantumCircuit(4, 4)
    qc.h(0); qc.cx(0, 1)
    qc.measure(range(4), range(4))
    counts, mps, _ = execute_circuit_mps(qc, SHOTS, 1024, SVD_CUTOFF)
    check(mps.get_max_bond_dim() <= 2, f"High chi_max: actual chi = {mps.get_max_bond_dim()}")


# ============================================================================