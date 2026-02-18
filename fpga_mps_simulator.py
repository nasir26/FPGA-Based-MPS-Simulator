#!/usr/bin/env python3
"""
FPGA Matrix Product State (MPS) Quantum Simulator
===================================================
Multi-card parallel MPS simulator for Xilinx Alveo U55C with HBM2.

MPS Representation:
  |psi> = Sum A[0]^{s0} . A[1]^{s1} . ... . A[n-1]^{s_{n-1}} |s0 s1 ... s_{n-1}>
  A[i] has shape (chi_left, 2, chi_right), chi is the bond dimension.

Key Properties:
  Memory:  O(n . chi^2 . 2)  vs O(2^n) for statevector
  1-qubit gate: O(chi^2)
  2-qubit gate (adjacent): O(chi^3) via contract-gate-SVD
  Non-adjacent: SWAP routing

Author: Nasir Ali, C-DAC Noida
Date: February 2026
"""

import sys
import time
import logging
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Union
import os
import multiprocessing as mp
from multiprocessing import Process, Queue
from datetime import datetime
import uuid
import atexit
import signal
from scipy.linalg import svd as scipy_svd

logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    import pyxrt as xrt
    XRT_AVAILABLE = True
except ImportError:
    XRT_AVAILABLE = False
    logger.warning("PyXRT not available - using CPU MPS engine")

try:
    from qiskit.result import Result
    QISKIT_RESULT_AVAILABLE = True
except ImportError:
    QISKIT_RESULT_AVAILABLE = False

# ============================================================================
# Constants
# ============================================================================

NUM_HBM_BANKS = 16
MAX_QUBITS_MPS = 128
DEFAULT_CHI_MAX = 256
DEFAULT_SVD_CUTOFF = 1e-10
WORDS_PER_GATE = 12

GATE_TYPES = {
    'h': 0, 'x': 1, 'y': 2, 'z': 3,
    's': 4, 't': 5, 'sdg': 6, 'tdg': 7,
    'rx': 8, 'ry': 9, 'rz': 10, 'p': 11, 'phase': 11, 'u1': 20,
    'sx': 18, 'sxdg': 19, 'u2': 21, 'u3': 22, 'id': 23,
    'cx': 12, 'cnot': 12, 'cy': 13, 'cz': 14, 'ch': 15,
    'swap': 16, 'cp': 24, 'cphase': 24,
    'crx': 25, 'cry': 26, 'crz': 27,
    'iswap': 28, 'ecr': 29, 'rxx': 30, 'ryy': 31, 'rzz': 32,
    'csx': 33, 'dcx': 34,
    'ccx': 17, 'toffoli': 17,
    'measure': 255, 'barrier': 254, 'reset': 253
}

TWO_QUBIT_GATE_CODES = {12, 13, 14, 15, 16, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34}
_active_mps_simulator = None

# ============================================================================
# Gate Matrix Builders
# ============================================================================

def _build_single_gate(name, params=None):
    """Build 2x2 unitary matrix for a single-qubit gate."""
    s2 = 1.0 / np.sqrt(2)
    if name in ('h',):
        return np.array([[s2, s2], [s2, -s2]], dtype=np.complex64)
    elif name in ('x',):
        return np.array([[0, 1], [1, 0]], dtype=np.complex64)
    elif name in ('y',):
        return np.array([[0, -1j], [1j, 0]], dtype=np.complex64)
    elif name in ('z',):
        return np.array([[1, 0], [0, -1]], dtype=np.complex64)
    elif name in ('s',):
        return np.array([[1, 0], [0, 1j]], dtype=np.complex64)
    elif name in ('sdg',):
        return np.array([[1, 0], [0, -1j]], dtype=np.complex64)
    elif name in ('t',):
        return np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex64)
    elif name in ('tdg',):
        return np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=np.complex64)
    elif name in ('rx',):
        t = float(params[0]) / 2.0
        return np.array([[np.cos(t), -1j * np.sin(t)], [-1j * np.sin(t), np.cos(t)]], dtype=np.complex64)
    elif name in ('ry',):
        t = float(params[0]) / 2.0
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], dtype=np.complex64)
    elif name in ('rz', 'p', 'phase', 'u1'):
        t = float(params[0]) / 2.0
        return np.array([[np.exp(-1j * t), 0], [0, np.exp(1j * t)]], dtype=np.complex64)
    elif name in ('sx',):
        return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex64)
    elif name in ('sxdg',):
        return 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]], dtype=np.complex64)
    elif name in ('u2',):
        phi, lam = float(params[0]), float(params[1])
        return s2 * np.array([
            [1, -np.exp(1j * lam)],
            [np.exp(1j * phi), np.exp(1j * (phi + lam))]
        ], dtype=np.complex64)
    elif name in ('u3',):
        theta, phi, lam = float(params[0]), float(params[1]), float(params[2])
        ct, st = np.cos(theta / 2), np.sin(theta / 2)
        return np.array([
            [ct, -st * np.exp(1j * lam)],
            [st * np.exp(1j * phi), ct * np.exp(1j * (phi + lam))]
        ], dtype=np.complex64)
    elif name in ('id',):
        return np.eye(2, dtype=np.complex64)
    else:
        logger.warning(f"Unknown single gate '{name}', using identity")
        return np.eye(2, dtype=np.complex64)


def _build_two_qubit_gate(name, params=None):
    """Build 4x4 unitary matrix for a two-qubit gate."""
    s2 = 1.0 / np.sqrt(2)
    I4 = np.eye(4, dtype=np.complex64)

    if name in ('cx', 'cnot'):
        g = I4.copy()
        g[2, 2] = 0; g[2, 3] = 1; g[3, 2] = 1; g[3, 3] = 0
        return g
    elif name == 'cy':
        g = I4.copy()
        g[2, 2] = 0; g[2, 3] = -1j; g[3, 2] = 1j; g[3, 3] = 0
        return g
    elif name == 'cz':
        g = I4.copy(); g[3, 3] = -1; return g
    elif name == 'ch':
        g = I4.copy()
        g[2, 2] = s2; g[2, 3] = s2; g[3, 2] = s2; g[3, 3] = -s2
        return g
    elif name == 'swap':
        g = I4.copy()
        g[1, 1] = 0; g[1, 2] = 1; g[2, 1] = 1; g[2, 2] = 0
        return g
    elif name in ('cp', 'cphase'):
        g = I4.copy(); g[3, 3] = np.exp(1j * float(params[0])); return g
    elif name == 'crx':
        t = float(params[0]) / 2.0
        g = I4.copy()
        g[2, 2] = np.cos(t); g[2, 3] = -1j * np.sin(t)
        g[3, 2] = -1j * np.sin(t); g[3, 3] = np.cos(t)
        return g
    elif name == 'cry':
        t = float(params[0]) / 2.0
        g = I4.copy()
        g[2, 2] = np.cos(t); g[2, 3] = -np.sin(t)
        g[3, 2] = np.sin(t); g[3, 3] = np.cos(t)
        return g
    elif name == 'crz':
        t = float(params[0]) / 2.0
        g = I4.copy()
        g[2, 2] = np.exp(-1j * t); g[3, 3] = np.exp(1j * t)
        return g
    elif name == 'iswap':
        g = np.zeros((4, 4), dtype=np.complex64)
        g[0, 0] = 1; g[1, 2] = 1j; g[2, 1] = 1j; g[3, 3] = 1
        return g
    elif name == 'ecr':
        g = np.zeros((4, 4), dtype=np.complex64)
        g[0, 1] = s2; g[0, 3] = 1j * s2
        g[1, 0] = s2; g[1, 2] = -1j * s2
        g[2, 1] = 1j * s2; g[2, 3] = s2
        g[3, 0] = -1j * s2; g[3, 2] = s2
        return g
    elif name == 'rxx':
        t = float(params[0]) / 2.0
        c, s = np.cos(t), np.sin(t)
        g = np.zeros((4, 4), dtype=np.complex64)
        g[0, 0] = c; g[0, 3] = -1j * s
        g[1, 1] = c; g[1, 2] = -1j * s
        g[2, 1] = -1j * s; g[2, 2] = c
        g[3, 0] = -1j * s; g[3, 3] = c
        return g
    elif name == 'ryy':
        t = float(params[0]) / 2.0
        c, s = np.cos(t), np.sin(t)
        g = np.zeros((4, 4), dtype=np.complex64)
        g[0, 0] = c; g[0, 3] = 1j * s
        g[1, 1] = c; g[1, 2] = -1j * s
        g[2, 1] = -1j * s; g[2, 2] = c
        g[3, 0] = 1j * s; g[3, 3] = c
        return g
    elif name == 'rzz':
        t = float(params[0]) / 2.0
        g = np.zeros((4, 4), dtype=np.complex64)
        g[0, 0] = np.exp(-1j * t); g[1, 1] = np.exp(1j * t)
        g[2, 2] = np.exp(1j * t); g[3, 3] = np.exp(-1j * t)
        return g
    elif name == 'csx':
        g = I4.copy()
        g[2, 2] = 0.5 * (1 + 1j); g[2, 3] = 0.5 * (1 - 1j)
        g[3, 2] = 0.5 * (1 - 1j); g[3, 3] = 0.5 * (1 + 1j)
        return g
    elif name == 'dcx':
        g = np.zeros((4, 4), dtype=np.complex64)
        g[0, 0] = 1; g[1, 2] = 1; g[2, 3] = 1; g[3, 1] = 1
        return g
    else:
        logger.warning(f"Unknown two-qubit gate '{name}', using identity")
        return I4.copy()


def _decompose_ccx(q0, q1, q2):
    """Decompose Toffoli (CCX) into two-qubit gates.
    Standard decomposition using H, T, Tdg, CX gates.
    Returns list of (gate_name, qubits, params) tuples."""
    gates = []
    gates.append(('h', [q2], None))
    gates.append(('cx', [q1, q2], None))
    gates.append(('tdg', [q2], None))
    gates.append(('cx', [q0, q2], None))
    gates.append(('t', [q2], None))
    gates.append(('cx', [q1, q2], None))
    gates.append(('tdg', [q2], None))
    gates.append(('cx', [q0, q2], None))
    gates.append(('t', [q1], None))
    gates.append(('t', [q2], None))
    gates.append(('cx', [q0, q1], None))
    gates.append(('t', [q0], None))
    gates.append(('tdg', [q1], None))
    gates.append(('cx', [q0, q1], None))
    gates.append(('h', [q2], None))
    return gates


# ============================================================================
# MPS State (CPU-side representation)
# ============================================================================

class MPSState:
    """Matrix Product State for n qubits."""

    def __init__(self, num_qubits, chi_max=DEFAULT_CHI_MAX, svd_cutoff=DEFAULT_SVD_CUTOFF):
        self.num_qubits = num_qubits
        self.chi_max = chi_max
        self.svd_cutoff = svd_cutoff
        self.tensors = []
        for _ in range(num_qubits):
            t = np.zeros((1, 2, 1), dtype=np.complex64)
            t[0, 0, 0] = 1.0
            self.tensors.append(t)

    def get_bond_dimensions(self):
        return [self.tensors[i].shape[2] for i in range(self.num_qubits - 1)]

    def get_max_bond_dim(self):
        if self.num_qubits <= 1:
            return 1
        return max(self.get_bond_dimensions())

    def apply_single_qubit_gate(self, site, gate):
        self.tensors[site] = np.einsum('ij,ljr->lir', gate, self.tensors[site])

    def apply_two_qubit_gate(self, site_l, site_r, gate):
        assert site_r == site_l + 1
        A_l = self.tensors[site_l]
        A_r = self.tensors[site_r]
        chi_l, _, chi_m = A_l.shape
        _, _, chi_r = A_r.shape

        theta = np.einsum('lpm,mqr->lpqr', A_l, A_r)
        theta_4d = theta.reshape(chi_l, 2, 2, chi_r)
        gate_4x4 = gate.reshape(2, 2, 2, 2)
        theta_4d = np.einsum('ijkl,ajbl->aibk', gate_4x4, theta_4d)
        theta = theta_4d.reshape(chi_l * 2, 2 * chi_r)

        U, S, Vt = scipy_svd(theta, full_matrices=False)
        K = min(len(S), self.chi_max)

        if self.svd_cutoff > 0 and len(S) > 0:
            total_sq = np.sum(S ** 2)
            if total_sq > 0:
                cumsum_rev = np.cumsum(S[::-1] ** 2)
                cutoff_sq = self.svd_cutoff ** 2 * total_sq
                keep = len(S) - np.searchsorted(cumsum_rev, cutoff_sq)
                K = min(K, max(1, keep))

        U = U[:, :K]; S = S[:K]; Vt = Vt[:K, :]
        US = U * S[np.newaxis, :]
        self.tensors[site_l] = US.reshape(chi_l, 2, K).astype(np.complex64)
        self.tensors[site_r] = Vt.reshape(K, 2, chi_r).astype(np.complex64)

    def apply_swap(self, site_l, site_r):
        swap_gate = np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]], dtype=np.complex64)
        self.apply_two_qubit_gate(site_l, site_r, swap_gate)

    def route_and_apply_two_qubit_gate(self, q0, q1, gate):
        if abs(q0 - q1) == 1:
            site_l = min(q0, q1)
            if q0 > q1:
                perm = [0, 2, 1, 3]
                gate = gate[np.ix_(perm, perm)]
            self.apply_two_qubit_gate(site_l, site_l + 1, gate)
            return
        if q0 < q1:
            for i in range(q0, q1 - 1):
                self.apply_swap(i, i + 1)
            self.apply_two_qubit_gate(q1 - 1, q1, gate)
            for i in range(q1 - 2, q0 - 1, -1):
                self.apply_swap(i, i + 1)
        else:
            for i in range(q0 - 1, q1, -1):
                self.apply_swap(i, i + 1)
            perm = [0, 2, 1, 3]
            gate_swapped = gate[np.ix_(perm, perm)]
            self.apply_two_qubit_gate(q1, q1 + 1, gate_swapped)
            for i in range(q1 + 1, q0):
                self.apply_swap(i, i + 1)

    def get_probabilities(self):
        if self.num_qubits > 25:
            raise ValueError(f"Full probs not feasible for {self.num_qubits} qubits")
        result = self.tensors[0].reshape(2, -1)
        for i in range(1, self.num_qubits):
            result = np.tensordot(result, self.tensors[i], axes=([-1], [0]))
            shape = result.shape
            result = result.reshape(-1, shape[-1])
        sv = result.squeeze()
        probs = np.abs(sv) ** 2
        total = np.sum(probs)
        if total > 0:
            probs /= total
        return probs

    def sample(self, shots, measured_qubits=None):
        if measured_qubits is None:
            measured_qubits = list(range(self.num_qubits))
        if self.num_qubits <= 25:
            return self._sample_from_probabilities(shots, measured_qubits)
        return self._sample_sequential(shots, measured_qubits)

    def _sample_from_probabilities(self, shots, measured_qubits):
        probs = self.get_probabilities()
        n = self.num_qubits
        probs = np.maximum(probs, 0)
        total = np.sum(probs)
        probs = probs / total if total > 0 else np.ones(len(probs)) / len(probs)
        rng = np.random.default_rng()
        indices = rng.choice(len(probs), size=shots, p=probs)
        meas = sorted(measured_qubits, reverse=True)
        counts = {}
        for idx in indices:
            full_str = format(idx, f'0{n}b')
            outcome = ''.join(full_str[n - 1 - q] for q in meas)
            counts[outcome] = counts.get(outcome, 0) + 1
        return counts

    def _sample_sequential(self, shots, measured_qubits):
        rng = np.random.default_rng()
        n = self.num_qubits
        meas = sorted(measured_qubits, reverse=True)
        counts = {}
        for _ in range(shots):
            bitstring = ['0'] * n
            env = np.ones((1, 1), dtype=np.complex64)
            for site in range(n):
                A = self.tensors[site]
                vecs = []
                probs_site = np.zeros(2, dtype=np.float64)
                for s in range(2):
                    v = env @ A[:, s, :]
                    probs_site[s] = np.real(np.sum(np.conj(v) * v))
                    vecs.append(v)
                total = np.sum(probs_site)
                probs_site = probs_site / total if total > 1e-30 else np.array([0.5, 0.5])
                s = rng.choice(2, p=probs_site)
                bitstring[site] = str(s)
                v = vecs[s]
                norm = np.sqrt(np.real(np.sum(np.conj(v) * v)))
                env = v / norm if norm > 1e-30 else v
            outcome = ''.join(bitstring[n - 1 - q] for q in meas)
            counts[outcome] = counts.get(outcome, 0) + 1
        return counts

    def get_statevector(self):
        if self.num_qubits > 25:
            return None
        result = self.tensors[0].reshape(2, -1)
        for i in range(1, self.num_qubits):
            result = np.tensordot(result, self.tensors[i], axes=([-1], [0]))
            shape = result.shape
            result = result.reshape(-1, shape[-1])
        sv = result.squeeze().astype(np.complex64)
        norm = np.linalg.norm(sv)
        if norm > 1e-10:
            sv /= norm
        return sv


# ============================================================================
# Circuit Executor (CPU MPS Engine)
# ============================================================================

def execute_circuit_mps(circuit, shots, chi_max, svd_cutoff):
    """Execute a Qiskit circuit on CPU MPS engine. Returns (counts, mps_state, exec_time)."""
    start = time.time()
    n = circuit.num_qubits
    mps = MPSState(n, chi_max=chi_max, svd_cutoff=svd_cutoff)
    measured_qubits = []

    # Parse and execute gates
    processed_gates = []
    for inst in circuit.data:
        gate_name = inst.operation.name.lower()
        if gate_name in ('barrier', 'reset', 'delay'):
            continue
        try:
            if hasattr(circuit, 'find_bit'):
                qubits = [circuit.find_bit(q).index for q in inst.qubits]
            else:
                qubits = [circuit.qubits.index(q) for q in inst.qubits]
        except Exception:
            qubits = list(range(len(inst.qubits)))
        params = getattr(inst.operation, 'params', [])

        if gate_name == 'measure':
            for q in qubits:
                if q not in measured_qubits:
                    measured_qubits.append(q)
            continue

        if gate_name in ('ccx', 'toffoli'):
            decomposed = _decompose_ccx(qubits[0], qubits[1], qubits[2])
            processed_gates.extend(decomposed)
        else:
            processed_gates.append((gate_name, qubits, params))

    for gate_name, qubits, params in processed_gates:
        gate_code = GATE_TYPES.get(gate_name, 255)
        if gate_code == 255:
            continue

        if gate_code in TWO_QUBIT_GATE_CODES:
            gate_mat = _build_two_qubit_gate(gate_name, params)
            mps.route_and_apply_two_qubit_gate(qubits[0], qubits[1], gate_mat)
        else:
            gate_mat = _build_single_gate(gate_name, params)
            mps.apply_single_qubit_gate(qubits[0], gate_mat)

    if not measured_qubits:
        measured_qubits = list(range(n))

    counts = mps.sample(shots, measured_qubits)
    exec_time = time.time() - start
    return counts, mps, exec_time


# ============================================================================
# FPGA Worker Process
# ============================================================================

def fpga_mps_worker_process(device_index, xclbin_path, job_queue, result_queue,
                            ready_event, shutdown_event, chi_max, svd_cutoff):
    """Worker that owns one FPGA device for MPS simulation."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    device = None
    kernel = None
    hbm_banks = []

    try:
        if XRT_AVAILABLE:
            try:
                device = xrt.device(device_index)
                xclbin_uuid = device.load_xclbin(xclbin_path)
                kernel = xrt.kernel(device, xclbin_uuid, "quantum_mps_simulator_kernel")

                max_tensor_size = chi_max * 2 * chi_max * 8
                max_per_bank = max(max_tensor_size * (MAX_QUBITS_MPS // NUM_HBM_BANKS + 1), 1024 * 1024)
                for i in range(NUM_HBM_BANKS):
                    group_id = kernel.group_id(i)
                    bo = xrt.bo(device, max_per_bank, xrt.bo.flags.normal, group_id)
                    hbm_banks.append(bo)
                logger.debug(f"MPS Worker {device_index}: FPGA ready")
            except Exception as e:
                logger.warning(f"MPS Worker {device_index}: FPGA init failed ({e}), using CPU fallback")
                device = None
                kernel = None

        ready_event.set()

        while not shutdown_event.is_set():
            try:
                job = job_queue.get(timeout=0.1)
            except:
                continue
            if job is None:
                break

            job_id, circuit_pickle, shots_val = job
            try:
                import pickle
                circuit = pickle.loads(circuit_pickle)

                if kernel is not None:
                    # FPGA execution path
                    counts, mps, exec_time = _execute_mps_on_fpga(
                        device, kernel, hbm_banks, circuit, shots_val, chi_max, svd_cutoff
                    )
                else:
                    # CPU fallback
                    counts, mps, exec_time = execute_circuit_mps(
                        circuit, shots_val, chi_max, svd_cutoff
                    )

                sv = mps.get_statevector()
                sv_bytes = sv.tobytes() if sv is not None else b''
                sv_shape = sv.shape if sv is not None else None
                bond_dims = mps.get_bond_dimensions()
                max_chi = mps.get_max_bond_dim()

                result_queue.put((
                    job_id, counts, sv_bytes, sv_shape,
                    bond_dims, max_chi, exec_time, device_index
                ))
            except Exception as e:
                logger.error(f"MPS Worker {device_index}: Job {job_id} failed - {e}")
                import traceback; traceback.print_exc()
                result_queue.put((job_id, {}, b'', None, [], 0, 0, device_index))

    except Exception as e:
        logger.error(f"MPS Worker {device_index}: Fatal - {e}")
        ready_event.set()
    finally:
        hbm_banks.clear()
        kernel = None
        device = None


def _execute_mps_on_fpga(device, kernel, hbm_banks, circuit, shots, chi_max, svd_cutoff):
    """
    Execute MPS circuit on FPGA hardware.

    Hybrid approach: the FPGA kernel handles tensor contractions and SVD,
    while the host manages the MPS state metadata and gate scheduling.
    Falls back to CPU MPS if the FPGA kernel encounters issues.
    """
    try:
        start = time.time()
        n = circuit.num_qubits
        mps = MPSState(n, chi_max=chi_max, svd_cutoff=svd_cutoff)
        measured_qubits = []

        # Prepare gate list (same as CPU path but encode for FPGA)
        processed_gates = []
        for inst in circuit.data:
            gate_name = inst.operation.name.lower()
            if gate_name in ('barrier', 'reset', 'delay'):
                continue
            try:
                if hasattr(circuit, 'find_bit'):
                    qubits = [circuit.find_bit(q).index for q in inst.qubits]
                else:
                    qubits = [circuit.qubits.index(q) for q in inst.qubits]
            except Exception:
                qubits = list(range(len(inst.qubits)))
            params = getattr(inst.operation, 'params', [])

            if gate_name == 'measure':
                for q in qubits:
                    if q not in measured_qubits:
                        measured_qubits.append(q)
                continue
            if gate_name in ('ccx', 'toffoli'):
                decomposed = _decompose_ccx(qubits[0], qubits[1], qubits[2])
                processed_gates.extend(decomposed)
            else:
                processed_gates.append((gate_name, qubits, params))

        # Encode gates for FPGA
        encoded = []
        for gate_name, qubits, params in processed_gates:
            gate_code = GATE_TYPES.get(gate_name, 255)
            if gate_code == 255:
                continue

            # Handle non-adjacent two-qubit gates: insert SWAP routing
            if gate_code in TWO_QUBIT_GATE_CODES and abs(qubits[0] - qubits[1]) > 1:
                # For FPGA, we need to encode the SWAP chain explicitly
                q0, q1 = qubits[0], qubits[1]
                if q0 < q1:
                    for i in range(q0, q1 - 1):
                        encoded.append(_encode_gate_word('swap', [i, i + 1], None, chi_max, svd_cutoff))
                    encoded.append(_encode_gate_word(gate_name, [q1 - 1, q1], params, chi_max, svd_cutoff))
                    for i in range(q1 - 2, q0 - 1, -1):
                        encoded.append(_encode_gate_word('swap', [i, i + 1], None, chi_max, svd_cutoff))
                else:
                    for i in range(q0 - 1, q1, -1):
                        encoded.append(_encode_gate_word('swap', [i, i + 1], None, chi_max, svd_cutoff))
                    encoded.append(_encode_gate_word(gate_name, [q1, q1 + 1], params, chi_max, svd_cutoff))
                    for i in range(q1 + 1, q0):
                        encoded.append(_encode_gate_word('swap', [i, i + 1], None, chi_max, svd_cutoff))
            else:
                encoded.append(_encode_gate_word(gate_name, qubits, params, chi_max, svd_cutoff))

        if not encoded:
            encoded.append([0] * WORDS_PER_GATE)

        gate_seq = np.array([w for word in encoded for w in word], dtype=np.int32)
        num_gates = len(encoded)

        # Build MPS metadata: [chi_left, chi_right, bank_id, offset] per site
        metadata = np.zeros(n * 4, dtype=np.int32)
        tensor_size_elems = chi_max * 2 * chi_max  # max elements per tensor
        for i in range(n):
            bank_id = i % NUM_HBM_BANKS
            offset = (i // NUM_HBM_BANKS) * tensor_size_elems
            metadata[i * 4 + 0] = mps.tensors[i].shape[0]  # chi_left
            metadata[i * 4 + 1] = mps.tensors[i].shape[2]  # chi_right
            metadata[i * 4 + 2] = bank_id
            metadata[i * 4 + 3] = offset

        # Write initial MPS tensors to HBM
        for i in range(n):
            bank_id = metadata[i * 4 + 2]
            offset = metadata[i * 4 + 3]
            t = mps.tensors[i].flatten()
            real_imag = np.empty(len(t) * 2, dtype=np.float32)
            real_imag[0::2] = t.real
            real_imag[1::2] = t.imag
            # Pad to tensor_size_elems
            padded = np.zeros(tensor_size_elems * 2, dtype=np.float32)
            padded[:len(real_imag)] = real_imag
            write_offset = offset * 8  # bytes
            hbm_banks[bank_id].write(padded.tobytes(), write_offset)
            hbm_banks[bank_id].sync(
                xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,
                len(padded) * 4, write_offset
            )

        # Allocate gate sequence buffer
        gate_size = len(gate_seq) * 4
        gate_bo = xrt.bo(device, gate_size, xrt.bo.flags.normal, kernel.group_id(16))
        gate_bo.write(gate_seq.tobytes(), 0)
        gate_bo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, gate_size, 0)

        # Allocate metadata buffers
        meta_size = len(metadata) * 4
        meta_bo = xrt.bo(device, meta_size, xrt.bo.flags.normal, kernel.group_id(17))
        meta_bo.write(metadata.tobytes(), 0)
        meta_bo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, meta_size, 0)

        updated_meta_bo = xrt.bo(device, meta_size, xrt.bo.flags.normal, kernel.group_id(18))

        # Execute kernel
        run = kernel(
            hbm_banks[0], hbm_banks[1], hbm_banks[2], hbm_banks[3],
            hbm_banks[4], hbm_banks[5], hbm_banks[6], hbm_banks[7],
            hbm_banks[8], hbm_banks[9], hbm_banks[10], hbm_banks[11],
            hbm_banks[12], hbm_banks[13], hbm_banks[14], hbm_banks[15],
            gate_bo, meta_bo, updated_meta_bo,
            num_gates, n, chi_max
        )
        run.wait()

        # Read updated metadata
        updated_meta_bo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, meta_size, 0)
        updated_metadata = np.frombuffer(updated_meta_bo.map(), dtype=np.int32, count=n * 4).copy()

        # Read tensors back from HBM
        for i in range(n):
            chi_l = updated_metadata[i * 4 + 0]
            chi_r = updated_metadata[i * 4 + 1]
            bank_id = updated_metadata[i * 4 + 2]
            offset = updated_metadata[i * 4 + 3]

            tensor_elems = chi_l * 2 * chi_r
            read_offset = offset * 8
            read_size = tensor_elems * 8
            hbm_banks[bank_id].sync(
                xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE,
                read_size, read_offset
            )
            buf = hbm_banks[bank_id].map()
            raw = np.frombuffer(buf, dtype=np.float32, count=tensor_elems * 2, offset=read_offset)
            complex_data = raw[0::2] + 1j * raw[1::2]
            mps.tensors[i] = complex_data.reshape(chi_l, 2, chi_r).astype(np.complex64)

        if not measured_qubits:
            measured_qubits = list(range(n))

        counts = mps.sample(shots, measured_qubits)
        exec_time = time.time() - start
        return counts, mps, exec_time

    except Exception as e:
        logger.warning(f"FPGA MPS execution failed ({e}), falling back to CPU")
        return execute_circuit_mps(circuit, shots, chi_max, svd_cutoff)


def _encode_gate_word(gate_name, qubits, params, chi_max, svd_cutoff):
    """Encode a single gate instruction as WORDS_PER_GATE integers."""
    word = [0] * WORDS_PER_GATE
    word[0] = GATE_TYPES.get(gate_name, 0)
    word[1] = qubits[0] if len(qubits) > 0 else 0
    word[2] = qubits[1] if len(qubits) > 1 else -1
    word[3] = qubits[2] if len(qubits) > 2 else -1

    if params:
        for i, p in enumerate(params[:3]):
            word[4 + i] = int(np.float32(float(p)).view(np.int32))

    word[7] = chi_max
    word[8] = int(np.float32(svd_cutoff).view(np.int32))
    return word


# ============================================================================
# Main Simulator Class
# ============================================================================

class FPGAMPSSimulator:
    """
    Multi-FPGA MPS Quantum Simulator.

    Uses multiprocessing for parallel circuit execution across FPGA cards.
    Falls back to CPU MPS engine if FPGA hardware is unavailable.

    Usage:
        sim = FPGAMPSSimulator(num_devices=4, chi_max=128)
        results = sim.run([qc1, qc2, qc3, qc4], shots=4096)
        sim.shutdown()
    """

    def __init__(self, xclbin_path=None, num_devices=4,
                 chi_max=DEFAULT_CHI_MAX, svd_cutoff=DEFAULT_SVD_CUTOFF):
        global _active_mps_simulator
        if _active_mps_simulator is not None:
            _active_mps_simulator.shutdown()
            _active_mps_simulator = None
            time.sleep(0.5)

        if xclbin_path is None:
            xclbin_path = "quantum_mps_simulator_kernel.xclbin"
        if not os.path.exists(xclbin_path):
            logger.warning(f"XCLBIN not found: {xclbin_path} — will use CPU MPS engine")

        self.xclbin_path = os.path.abspath(xclbin_path) if os.path.exists(xclbin_path) else xclbin_path
        self.num_devices = num_devices
        self.chi_max = chi_max
        self.svd_cutoff = svd_cutoff
        self._shutdown_called = False
        self.use_cpu_only = not os.path.exists(xclbin_path) or not XRT_AVAILABLE

        self.job_queues = []
        self.result_queue = mp.Queue()
        self.ready_events = []
        self.shutdown_events = []
        self.workers = []

        if not self.use_cpu_only:
            self._spawn_workers()
            self._wait_for_workers()

        _active_mps_simulator = self
        atexit.register(self.shutdown)

    def _spawn_workers(self):
        for device_idx in range(self.num_devices):
            job_queue = mp.Queue()
            ready_event = mp.Event()
            shutdown_event = mp.Event()
            worker = Process(
                target=fpga_mps_worker_process,
                args=(device_idx, self.xclbin_path, job_queue, self.result_queue,
                      ready_event, shutdown_event, self.chi_max, self.svd_cutoff),
                daemon=True
            )
            worker.start()
            self.job_queues.append(job_queue)
            self.ready_events.append(ready_event)
            self.shutdown_events.append(shutdown_event)
            self.workers.append(worker)

    def _wait_for_workers(self, timeout=60.0):
        start = time.time()
        for i, event in enumerate(self.ready_events):
            remaining = timeout - (time.time() - start)
            if remaining <= 0:
                raise TimeoutError("Worker init timed out")
            if not event.wait(timeout=remaining):
                logger.warning(f"Worker {i} did not initialize in time")

    def run(self, circuits, shots=1024, **kwargs):
        if self._shutdown_called:
            raise RuntimeError("Simulator has been shut down")
        if not isinstance(circuits, list):
            circuits = [circuits]
        num_circuits = len(circuits)

        if self.use_cpu_only:
            return self._run_cpu(circuits, shots)

        start_time = time.time()
        active_workers = [i for i, w in enumerate(self.workers) if w.is_alive()]
        if not active_workers:
            return self._run_cpu(circuits, shots)

        import pickle
        for idx, circuit in enumerate(circuits):
            worker_idx = active_workers[idx % len(active_workers)]
            circuit_bytes = pickle.dumps(circuit)
            self.job_queues[worker_idx].put((idx, circuit_bytes, shots))

        results = [None] * num_circuits
        received = 0
        while received < num_circuits:
            try:
                result = self.result_queue.get(timeout=300)
                job_id, counts, sv_bytes, sv_shape, bond_dims, max_chi, exec_time, dev_idx = result
                sv = np.frombuffer(sv_bytes, dtype=np.complex64).copy() if sv_bytes else None
                if sv is not None and sv_shape is not None:
                    sv = sv.reshape(sv_shape)
                results[job_id] = {
                    'success': len(counts) > 0,
                    'data': {'counts': counts, 'statevector': sv,
                             'bond_dimensions': bond_dims, 'max_chi': max_chi},
                    'time': exec_time,
                    'device': dev_idx,
                    'name': getattr(circuits[job_id], 'name', f'circuit_{job_id}')
                }
                received += 1
            except Exception as e:
                logger.error(f"Error collecting result: {e}")
                break

        return MPSSimulatorResult(results, shots)

    def _run_cpu(self, circuits, shots):
        results = []
        for i, circuit in enumerate(circuits):
            counts, mps, exec_time = execute_circuit_mps(
                circuit, shots, self.chi_max, self.svd_cutoff
            )
            sv = mps.get_statevector()
            results.append({
                'success': len(counts) > 0,
                'data': {'counts': counts, 'statevector': sv,
                         'bond_dimensions': mps.get_bond_dimensions(),
                         'max_chi': mps.get_max_bond_dim()},
                'time': exec_time,
                'device': -1,
                'name': getattr(circuit, 'name', f'circuit_{i}')
            })
        return MPSSimulatorResult(results, shots)

    def get_device_stats(self):
        return [{
            'device_index': i,
            'alive': self.workers[i].is_alive() if i < len(self.workers) else False,
            'pid': self.workers[i].pid if i < len(self.workers) else None
        } for i in range(self.num_devices)]

    def shutdown(self):
        global _active_mps_simulator
        if self._shutdown_called:
            return
        self._shutdown_called = True
        for event in self.shutdown_events:
            event.set()
        for q in self.job_queues:
            try: q.put_nowait(None)
            except: pass
        for worker in self.workers:
            worker.join(timeout=2)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=1)
        for q in self.job_queues:
            try:
                while not q.empty(): q.get_nowait()
            except: pass
        try:
            while not self.result_queue.empty(): self.result_queue.get_nowait()
        except: pass
        if _active_mps_simulator is self:
            _active_mps_simulator = None

    def __del__(self):
        try: self.shutdown()
        except: pass

    def __enter__(self): return self
    def __exit__(self, *args): self.shutdown(); return False


# ============================================================================
# Result Class
# ============================================================================

class MPSSimulatorResult:
    """Qiskit-compatible result container for MPS simulation."""

    def __init__(self, results_list, shots):
        self.results = results_list
        self._shots = shots

    def get_counts(self, index=0):
        if index < len(self.results) and self.results[index]:
            return self.results[index]['data'].get('counts', {})
        return {}

    def data(self, index=0):
        if index < len(self.results) and self.results[index]:
            return self.results[index]['data']
        return {}

    def get_statevector(self, index=0):
        if index < len(self.results) and self.results[index]:
            return self.results[index]['data'].get('statevector')
        return None

    def get_bond_dimensions(self, index=0):
        if index < len(self.results) and self.results[index]:
            return self.results[index]['data'].get('bond_dimensions', [])
        return []

    def get_max_chi(self, index=0):
        if index < len(self.results) and self.results[index]:
            return self.results[index]['data'].get('max_chi', 0)
        return 0

    def get_execution_time(self, index=0):
        if index < len(self.results) and self.results[index]:
            return self.results[index].get('time', 0.0)
        return 0.0

    def get_device(self, index=0):
        if index < len(self.results) and self.results[index]:
            return self.results[index].get('device', -1)
        return -1

    def success(self):
        return all(r.get('success', False) for r in self.results if r)

    def __len__(self):
        return len(self.results)


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("FPGA Matrix Product State (MPS) Quantum Simulator")
    print("=" * 55)
    print(f"XRT Available:     {XRT_AVAILABLE}")
    print(f"Max Qubits (MPS):  {MAX_QUBITS_MPS}")
    print(f"Default chi_max:   {DEFAULT_CHI_MAX}")
    print(f"HBM Banks:         {NUM_HBM_BANKS}")
    print(f"\nSupported Gates:")
    print(f"  Single: H, X, Y, Z, S, Sdg, T, Tdg, RX, RY, RZ, P, SX, SXdg, U1, U2, U3")
    print(f"  Two-Q:  CX, CY, CZ, CH, SWAP, CP, CRX, CRY, CRZ, iSWAP, ECR, RXX, RYY, RZZ, CSX, DCX")
    print(f"  Three:  CCX (Toffoli) — auto-decomposed")
    print(f"\nUsage:")
    print(f"  from fpga_mps_simulator import FPGAMPSSimulator")
    print(f"  sim = FPGAMPSSimulator(num_devices=4, chi_max=128)")
    print(f"  results = sim.run([qc1, qc2, qc3, qc4], shots=4096)")
    print(f"  sim.shutdown()")