/**
 * FPGA Matrix Product State (MPS) Quantum Simulator Kernel
 * =========================================================
 * 
 * HLS kernel for Xilinx Alveo U55C with HBM2 memory.
 * 
 * Architecture:
 *   - N-qubit state represented as chain of rank-3 tensors A[i]
 *   - Each tensor A[i] has shape (chi_left, 2, chi_right) stored as complex64
 *   - Tensors distributed across 16 HBM banks
 *   - Single-qubit gates: local tensor update O(chi^2)
 *   - Two-qubit gates: contract neighbors, apply gate, SVD split with truncation
 *   - Jacobi one-sided SVD implemented in HLS for on-chip decomposition
 * 
 * Memory Layout per HBM Bank:
 *   Bank i stores tensor data for qubit sites assigned to it.
 *   Each tensor A[site] is stored as flat array: A[l, p, r] at offset
 *     l * (2 * chi_right) + p * chi_right + r
 *   Max tensor size per site: chi_max * 2 * chi_max * 8 bytes
 * 
 * Gate Instruction Format (12 ints per gate):
 *   [0] gate_type    [1] q0          [2] q1          [3] q2
 *   [4] param0_bits  [5] param1_bits [6] param2_bits  [7] chi_max
 *   [8] svd_cutoff_bits [9] reserved [10] reserved    [11] reserved
 * 
 * Supported Gates: H, X, Y, Z, S, T, Sdg, Tdg, RX, RY, RZ, P,
 *                  CX, CY, CZ, CH, SWAP, CCX, U1, U2, U3,
 *                  SX, SXdg, iSWAP, ECR, RXX, RYY, RZZ, CP
 * 
 * Author: Nasir Ali, C-DAC Noida
 * Date: February 2026
 * Target: Xilinx Alveo U55C (HBM2, Vitis HLS 2022.2+)
 */

#include <hls_stream.h>
#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_math.h>

// ============================================================================
// Type Definitions
// ============================================================================

/**
 * HLS-safe complex float type.
 * std::complex<float> causes Vitis HLS to emit calls to cabsf/csqrtf
 * which are undefined in the HLS synthesis library. We define our own
 * lightweight complex struct with only the arithmetic we need.
 */
struct cfloat_t {
    float re;
    float im;

    cfloat_t() : re(0.0f), im(0.0f) {}
    cfloat_t(float r, float i) : re(r), im(i) {}

    cfloat_t operator+(const cfloat_t& o) const {
        #pragma HLS INLINE
        return cfloat_t(re + o.re, im + o.im);
    }
    cfloat_t operator-(const cfloat_t& o) const {
        #pragma HLS INLINE
        return cfloat_t(re - o.re, im - o.im);
    }
    cfloat_t operator*(const cfloat_t& o) const {
        #pragma HLS INLINE
        return cfloat_t(re * o.re - im * o.im, re * o.im + im * o.re);
    }
    cfloat_t operator*(float s) const {
        #pragma HLS INLINE
        return cfloat_t(re * s, im * s);
    }
    cfloat_t& operator+=(const cfloat_t& o) {
        #pragma HLS INLINE
        re += o.re;
        im += o.im;
        return *this;
    }
};

typedef float real_t;

// Fixed-point for internal SVD iteration (better FPGA utilization than float)
typedef ap_fixed<32, 16> svd_fixed_t;

// ============================================================================
// HLS-safe complex helpers (replaces std::abs, std::norm, std::conj)
// ============================================================================

/**
 * Squared magnitude: |z|^2 = re^2 + im^2
 * Replaces std::norm(complex) which calls cabsf internally in HLS.
 */
inline float c_norm_sq(const cfloat_t& z) {
    #pragma HLS INLINE
    return z.re * z.re + z.im * z.im;
}

/**
 * Magnitude: |z| = sqrt(re^2 + im^2)
 * Replaces std::abs(complex) which calls cabsf — the root cause of the build error.
 */
inline float c_abs(const cfloat_t& z) {
    #pragma HLS INLINE
    return hls::sqrtf(z.re * z.re + z.im * z.im);
}

/**
 * Conjugate: conj(z) = (re, -im)
 * Replaces std::conj(complex).
 */
inline cfloat_t c_conj(const cfloat_t& z) {
    #pragma HLS INLINE
    return cfloat_t(z.re, -z.im);
}

// ============================================================================
// Constants
// ============================================================================

#define NUM_HBM_BANKS       16
#define MAX_QUBITS          128   // MPS can handle many more qubits than statevector
#define MAX_CHI             256   // Maximum bond dimension
#define MAX_THETA_SIZE      (MAX_CHI * 2 * MAX_CHI * 2)  // For two-site tensor
#define SVD_MAX_ITER        64    // Jacobi SVD iterations
#define SVD_TOL             1e-7f // SVD convergence tolerance
#define WORDS_PER_GATE      12    // Instruction width

// ============================================================================
// Gate Type Enumerations — Complete Gate Set
// ============================================================================

// Single-qubit gates
#define GATE_H       0
#define GATE_X       1
#define GATE_Y       2
#define GATE_Z       3
#define GATE_S       4
#define GATE_T       5
#define GATE_SDG     6
#define GATE_TDG     7
#define GATE_RX      8
#define GATE_RY      9
#define GATE_RZ      10
#define GATE_P       11   // Phase gate (= U1)
#define GATE_SX      18   // sqrt(X)
#define GATE_SXDG    19   // sqrt(X)†
#define GATE_U1      20   // U1(λ) = P(λ)
#define GATE_U2      21   // U2(φ, λ)
#define GATE_U3      22   // U3(θ, φ, λ)
#define GATE_ID      23   // Identity

// Two-qubit gates
#define GATE_CX      12   // CNOT
#define GATE_CY      13
#define GATE_CZ      14
#define GATE_CH      15
#define GATE_SWAP    16
#define GATE_CCX     17   // Toffoli (decomposed into 2-qubit before reaching kernel)
#define GATE_CP      24   // Controlled-Phase
#define GATE_CRX     25   // Controlled-RX
#define GATE_CRY     26   // Controlled-RY
#define GATE_CRZ     27   // Controlled-RZ
#define GATE_ISWAP   28   // iSWAP
#define GATE_ECR     29   // Echoed Cross-Resonance
#define GATE_RXX     30   // Ising XX coupling
#define GATE_RYY     31   // Ising YY coupling
#define GATE_RZZ     32   // Ising ZZ coupling
#define GATE_CSX     33   // Controlled-SX
#define GATE_DCX     34   // Double-CX (CX01 · CX10)

// ============================================================================
// On-chip BRAM tensor storage (for active computation)
// ============================================================================

// Two-site theta tensor: max (chi * 2) x (2 * chi) = (2*chi)^2 complex
static cfloat_t theta_buf[MAX_CHI * 2 * MAX_CHI * 2];

// SVD workspace
static cfloat_t U_buf[MAX_CHI * 2 * MAX_CHI * 2];
static real_t   S_buf[MAX_CHI * 2];
static cfloat_t Vt_buf[MAX_CHI * 2 * MAX_CHI * 2];

// Single-site tensor workspace
static cfloat_t site_buf[MAX_CHI * 2 * MAX_CHI];

// Gate matrix (up to 4x4 for two-qubit gates)
static cfloat_t gate_mat[16];


// ============================================================================
// HBM Bank Pointer Selection
// ============================================================================

inline cfloat_t* get_bank_ptr(
    int bank_id,
    cfloat_t* b0,  cfloat_t* b1,  cfloat_t* b2,  cfloat_t* b3,
    cfloat_t* b4,  cfloat_t* b5,  cfloat_t* b6,  cfloat_t* b7,
    cfloat_t* b8,  cfloat_t* b9,  cfloat_t* b10, cfloat_t* b11,
    cfloat_t* b12, cfloat_t* b13, cfloat_t* b14, cfloat_t* b15
) {
    #pragma HLS INLINE
    switch(bank_id) {
        case 0: return b0;   case 1: return b1;   case 2: return b2;   case 3: return b3;
        case 4: return b4;   case 5: return b5;   case 6: return b6;   case 7: return b7;
        case 8: return b8;   case 9: return b9;   case 10: return b10; case 11: return b11;
        case 12: return b12; case 13: return b13; case 14: return b14; case 15: return b15;
        default: return b0;
    }
}


// ============================================================================
// Gate Matrix Construction — Complete Gate Set
// ============================================================================

/**
 * Build 2x2 gate matrix for single-qubit gates.
 * Stored in gate_mat[0..3] as row-major: [g00, g01, g10, g11]
 */
void build_single_gate_matrix(int gate_type, real_t p0, real_t p1, real_t p2) {
    #pragma HLS INLINE off
    
    const real_t SQRT1_2 = 0.707106781f;
    const real_t PI = 3.14159265358979f;
    
    // Default to identity
    gate_mat[0] = cfloat_t(1, 0);  gate_mat[1] = cfloat_t(0, 0);
    gate_mat[2] = cfloat_t(0, 0);  gate_mat[3] = cfloat_t(1, 0);
    
    switch(gate_type) {
        case GATE_H:
            gate_mat[0] = cfloat_t(SQRT1_2, 0);   gate_mat[1] = cfloat_t(SQRT1_2, 0);
            gate_mat[2] = cfloat_t(SQRT1_2, 0);   gate_mat[3] = cfloat_t(-SQRT1_2, 0);
            break;
            
        case GATE_X:
            gate_mat[0] = cfloat_t(0, 0);  gate_mat[1] = cfloat_t(1, 0);
            gate_mat[2] = cfloat_t(1, 0);  gate_mat[3] = cfloat_t(0, 0);
            break;
            
        case GATE_Y:
            gate_mat[0] = cfloat_t(0, 0);   gate_mat[1] = cfloat_t(0, -1);
            gate_mat[2] = cfloat_t(0, 1);   gate_mat[3] = cfloat_t(0, 0);
            break;
            
        case GATE_Z:
            gate_mat[0] = cfloat_t(1, 0);  gate_mat[1] = cfloat_t(0, 0);
            gate_mat[2] = cfloat_t(0, 0);  gate_mat[3] = cfloat_t(-1, 0);
            break;
            
        case GATE_S:
            gate_mat[0] = cfloat_t(1, 0);  gate_mat[1] = cfloat_t(0, 0);
            gate_mat[2] = cfloat_t(0, 0);  gate_mat[3] = cfloat_t(0, 1);
            break;
            
        case GATE_SDG:
            gate_mat[0] = cfloat_t(1, 0);  gate_mat[1] = cfloat_t(0, 0);
            gate_mat[2] = cfloat_t(0, 0);  gate_mat[3] = cfloat_t(0, -1);
            break;
            
        case GATE_T: {
            real_t c = hls::cosf(PI / 4.0f);
            real_t s = hls::sinf(PI / 4.0f);
            gate_mat[0] = cfloat_t(1, 0);  gate_mat[1] = cfloat_t(0, 0);
            gate_mat[2] = cfloat_t(0, 0);  gate_mat[3] = cfloat_t(c, s);
            break;
        }
        
        case GATE_TDG: {
            real_t c = hls::cosf(PI / 4.0f);
            real_t s = hls::sinf(PI / 4.0f);
            gate_mat[0] = cfloat_t(1, 0);  gate_mat[1] = cfloat_t(0, 0);
            gate_mat[2] = cfloat_t(0, 0);  gate_mat[3] = cfloat_t(c, -s);
            break;
        }
        
        case GATE_RX: {
            real_t c = hls::cosf(p0 / 2.0f);
            real_t s = hls::sinf(p0 / 2.0f);
            gate_mat[0] = cfloat_t(c, 0);     gate_mat[1] = cfloat_t(0, -s);
            gate_mat[2] = cfloat_t(0, -s);    gate_mat[3] = cfloat_t(c, 0);
            break;
        }
        
        case GATE_RY: {
            real_t c = hls::cosf(p0 / 2.0f);
            real_t s = hls::sinf(p0 / 2.0f);
            gate_mat[0] = cfloat_t(c, 0);   gate_mat[1] = cfloat_t(-s, 0);
            gate_mat[2] = cfloat_t(s, 0);   gate_mat[3] = cfloat_t(c, 0);
            break;
        }
        
        case GATE_RZ:
        case GATE_P:
        case GATE_U1: {
            real_t c = hls::cosf(p0 / 2.0f);
            real_t s = hls::sinf(p0 / 2.0f);
            gate_mat[0] = cfloat_t(c, -s);  gate_mat[1] = cfloat_t(0, 0);
            gate_mat[2] = cfloat_t(0, 0);   gate_mat[3] = cfloat_t(c, s);
            break;
        }
        
        case GATE_SX: {
            // sqrt(X) = 0.5 * [[1+i, 1-i], [1-i, 1+i]]
            gate_mat[0] = cfloat_t(0.5f, 0.5f);   gate_mat[1] = cfloat_t(0.5f, -0.5f);
            gate_mat[2] = cfloat_t(0.5f, -0.5f);  gate_mat[3] = cfloat_t(0.5f, 0.5f);
            break;
        }
        
        case GATE_SXDG: {
            // sqrt(X)† = 0.5 * [[1-i, 1+i], [1+i, 1-i]]
            gate_mat[0] = cfloat_t(0.5f, -0.5f);  gate_mat[1] = cfloat_t(0.5f, 0.5f);
            gate_mat[2] = cfloat_t(0.5f, 0.5f);   gate_mat[3] = cfloat_t(0.5f, -0.5f);
            break;
        }
        
        case GATE_U2: {
            // U2(phi, lambda) = (1/sqrt(2)) * [[1, -e^{i*lambda}], [e^{i*phi}, e^{i*(phi+lambda)}]]
            real_t cp = hls::cosf(p0);
            real_t sp = hls::sinf(p0);
            real_t cl = hls::cosf(p1);
            real_t sl = hls::sinf(p1);
            real_t cpl = hls::cosf(p0 + p1);
            real_t spl = hls::sinf(p0 + p1);
            gate_mat[0] = cfloat_t(SQRT1_2, 0);
            gate_mat[1] = cfloat_t(-SQRT1_2 * cl, -SQRT1_2 * sl);
            gate_mat[2] = cfloat_t(SQRT1_2 * cp, SQRT1_2 * sp);
            gate_mat[3] = cfloat_t(SQRT1_2 * cpl, SQRT1_2 * spl);
            break;
        }
        
        case GATE_U3: {
            // U3(theta, phi, lambda)
            real_t ct = hls::cosf(p0 / 2.0f);
            real_t st = hls::sinf(p0 / 2.0f);
            real_t cp = hls::cosf(p1);
            real_t sp = hls::sinf(p1);
            real_t cl = hls::cosf(p2);
            real_t sl = hls::sinf(p2);
            real_t cpl = hls::cosf(p1 + p2);
            real_t spl = hls::sinf(p1 + p2);
            gate_mat[0] = cfloat_t(ct, 0);
            gate_mat[1] = cfloat_t(-st * cl, -st * sl);
            gate_mat[2] = cfloat_t(st * cp, st * sp);
            gate_mat[3] = cfloat_t(ct * cpl, ct * spl);
            break;
        }
        
        case GATE_ID:
            // Already identity
            break;
            
        default:
            // Unknown gate → identity (safe fallback)
            break;
    }
}


/**
 * Build 4x4 gate matrix for two-qubit gates.
 * Stored in gate_mat[0..15] as row-major in computational basis
 * {|00>, |01>, |10>, |11>}.
 */
void build_two_qubit_gate_matrix(int gate_type, real_t p0, real_t p1, real_t p2) {
    #pragma HLS INLINE off
    
    const real_t SQRT1_2 = 0.707106781f;
    const real_t PI = 3.14159265358979f;
    
    // Initialize to identity
    TWO_Q_INIT: for (int i = 0; i < 16; i++) {
        #pragma HLS UNROLL
        gate_mat[i] = cfloat_t(0, 0);
    }
    gate_mat[0]  = cfloat_t(1, 0);   // |00><00|
    gate_mat[5]  = cfloat_t(1, 0);   // |01><01|
    gate_mat[10] = cfloat_t(1, 0);   // |10><10|
    gate_mat[15] = cfloat_t(1, 0);   // |11><11|
    
    switch(gate_type) {
        case GATE_CX: {
            // CNOT: |00>→|00>, |01>→|01>, |10>→|11>, |11>→|10>
            gate_mat[10] = cfloat_t(0, 0);  gate_mat[11] = cfloat_t(1, 0);
            gate_mat[14] = cfloat_t(1, 0);  gate_mat[15] = cfloat_t(0, 0);
            break;
        }
        
        case GATE_CY: {
            // CY: control=|1> → apply Y to target
            gate_mat[10] = cfloat_t(0, 0);  gate_mat[11] = cfloat_t(0, -1);
            gate_mat[14] = cfloat_t(0, 1);  gate_mat[15] = cfloat_t(0, 0);
            break;
        }
        
        case GATE_CZ: {
            // CZ: |11> → -|11>
            gate_mat[15] = cfloat_t(-1, 0);
            break;
        }
        
        case GATE_CH: {
            // CH: control=|1> → apply H to target
            gate_mat[10] = cfloat_t(SQRT1_2, 0);  gate_mat[11] = cfloat_t(SQRT1_2, 0);
            gate_mat[14] = cfloat_t(SQRT1_2, 0);  gate_mat[15] = cfloat_t(-SQRT1_2, 0);
            break;
        }
        
        case GATE_SWAP: {
            // SWAP: |01> ↔ |10>
            gate_mat[5]  = cfloat_t(0, 0);  gate_mat[6]  = cfloat_t(1, 0);
            gate_mat[9]  = cfloat_t(1, 0);  gate_mat[10] = cfloat_t(0, 0);
            break;
        }
        
        case GATE_CP: {
            // Controlled-Phase: |11> → e^{i*p0} |11>
            real_t c = hls::cosf(p0);
            real_t s = hls::sinf(p0);
            gate_mat[15] = cfloat_t(c, s);
            break;
        }
        
        case GATE_CRX: {
            // Controlled-RX(p0)
            real_t c = hls::cosf(p0 / 2.0f);
            real_t s = hls::sinf(p0 / 2.0f);
            gate_mat[10] = cfloat_t(c, 0);     gate_mat[11] = cfloat_t(0, -s);
            gate_mat[14] = cfloat_t(0, -s);    gate_mat[15] = cfloat_t(c, 0);
            break;
        }
        
        case GATE_CRY: {
            real_t c = hls::cosf(p0 / 2.0f);
            real_t s = hls::sinf(p0 / 2.0f);
            gate_mat[10] = cfloat_t(c, 0);   gate_mat[11] = cfloat_t(-s, 0);
            gate_mat[14] = cfloat_t(s, 0);   gate_mat[15] = cfloat_t(c, 0);
            break;
        }
        
        case GATE_CRZ: {
            real_t c = hls::cosf(p0 / 2.0f);
            real_t s = hls::sinf(p0 / 2.0f);
            gate_mat[10] = cfloat_t(c, -s);  gate_mat[11] = cfloat_t(0, 0);
            gate_mat[14] = cfloat_t(0, 0);   gate_mat[15] = cfloat_t(c, s);
            break;
        }
        
        case GATE_ISWAP: {
            // iSWAP: |01> → i|10>, |10> → i|01>
            gate_mat[5]  = cfloat_t(0, 0);  gate_mat[6]  = cfloat_t(0, 1);
            gate_mat[9]  = cfloat_t(0, 1);  gate_mat[10] = cfloat_t(0, 0);
            break;
        }
        
        case GATE_ECR: {
            // ECR (Echoed Cross-Resonance): (1/sqrt(2)) * diag block structure
            gate_mat[0]  = cfloat_t(0, 0);        gate_mat[1]  = cfloat_t(SQRT1_2, 0);
            gate_mat[2]  = cfloat_t(0, 0);        gate_mat[3]  = cfloat_t(0, SQRT1_2);
            gate_mat[4]  = cfloat_t(SQRT1_2, 0);  gate_mat[5]  = cfloat_t(0, 0);
            gate_mat[6]  = cfloat_t(0, -SQRT1_2); gate_mat[7]  = cfloat_t(0, 0);
            gate_mat[8]  = cfloat_t(0, 0);        gate_mat[9]  = cfloat_t(0, SQRT1_2);
            gate_mat[10] = cfloat_t(0, 0);        gate_mat[11] = cfloat_t(SQRT1_2, 0);
            gate_mat[12] = cfloat_t(0, -SQRT1_2); gate_mat[13] = cfloat_t(0, 0);
            gate_mat[14] = cfloat_t(SQRT1_2, 0);  gate_mat[15] = cfloat_t(0, 0);
            break;
        }
        
        case GATE_RXX: {
            // RXX(θ) = exp(-i θ/2 X⊗X)
            real_t c = hls::cosf(p0 / 2.0f);
            real_t s = hls::sinf(p0 / 2.0f);
            gate_mat[0]  = cfloat_t(c, 0);    gate_mat[1]  = cfloat_t(0, 0);
            gate_mat[2]  = cfloat_t(0, 0);    gate_mat[3]  = cfloat_t(0, -s);
            gate_mat[4]  = cfloat_t(0, 0);    gate_mat[5]  = cfloat_t(c, 0);
            gate_mat[6]  = cfloat_t(0, -s);   gate_mat[7]  = cfloat_t(0, 0);
            gate_mat[8]  = cfloat_t(0, 0);    gate_mat[9]  = cfloat_t(0, -s);
            gate_mat[10] = cfloat_t(c, 0);    gate_mat[11] = cfloat_t(0, 0);
            gate_mat[12] = cfloat_t(0, -s);   gate_mat[13] = cfloat_t(0, 0);
            gate_mat[14] = cfloat_t(0, 0);    gate_mat[15] = cfloat_t(c, 0);
            break;
        }
        
        case GATE_RYY: {
            // RYY(θ) = exp(-i θ/2 Y⊗Y)
            real_t c = hls::cosf(p0 / 2.0f);
            real_t s = hls::sinf(p0 / 2.0f);
            gate_mat[0]  = cfloat_t(c, 0);    gate_mat[1]  = cfloat_t(0, 0);
            gate_mat[2]  = cfloat_t(0, 0);    gate_mat[3]  = cfloat_t(0, s);
            gate_mat[4]  = cfloat_t(0, 0);    gate_mat[5]  = cfloat_t(c, 0);
            gate_mat[6]  = cfloat_t(0, -s);   gate_mat[7]  = cfloat_t(0, 0);
            gate_mat[8]  = cfloat_t(0, 0);    gate_mat[9]  = cfloat_t(0, -s);
            gate_mat[10] = cfloat_t(c, 0);    gate_mat[11] = cfloat_t(0, 0);
            gate_mat[12] = cfloat_t(0, s);    gate_mat[13] = cfloat_t(0, 0);
            gate_mat[14] = cfloat_t(0, 0);    gate_mat[15] = cfloat_t(c, 0);
            break;
        }
        
        case GATE_RZZ: {
            // RZZ(θ) = exp(-i θ/2 Z⊗Z) = diag(e^{-iθ/2}, e^{iθ/2}, e^{iθ/2}, e^{-iθ/2})
            real_t c = hls::cosf(p0 / 2.0f);
            real_t s = hls::sinf(p0 / 2.0f);
            gate_mat[0]  = cfloat_t(c, -s);
            gate_mat[5]  = cfloat_t(c, s);
            gate_mat[10] = cfloat_t(c, s);
            gate_mat[15] = cfloat_t(c, -s);
            break;
        }
        
        case GATE_CSX: {
            // Controlled-SX: control=|1> → apply SX to target
            gate_mat[10] = cfloat_t(0.5f, 0.5f);   gate_mat[11] = cfloat_t(0.5f, -0.5f);
            gate_mat[14] = cfloat_t(0.5f, -0.5f);  gate_mat[15] = cfloat_t(0.5f, 0.5f);
            break;
        }
        
        case GATE_DCX: {
            // DCX = CX(0,1) · CX(1,0)
            // |00>→|00>, |01>→|10>, |10>→|11>, |11>→|01>
            gate_mat[0]  = cfloat_t(1, 0); gate_mat[1]  = cfloat_t(0, 0);
            gate_mat[2]  = cfloat_t(0, 0); gate_mat[3]  = cfloat_t(0, 0);
            gate_mat[4]  = cfloat_t(0, 0); gate_mat[5]  = cfloat_t(0, 0);
            gate_mat[6]  = cfloat_t(1, 0); gate_mat[7]  = cfloat_t(0, 0);
            gate_mat[8]  = cfloat_t(0, 0); gate_mat[9]  = cfloat_t(0, 0);
            gate_mat[10] = cfloat_t(0, 0); gate_mat[11] = cfloat_t(1, 0);
            gate_mat[12] = cfloat_t(0, 0); gate_mat[13] = cfloat_t(1, 0);
            gate_mat[14] = cfloat_t(0, 0); gate_mat[15] = cfloat_t(0, 0);
            break;
        }
        
        default:
            // Identity (already set)
            break;
    }
}


// ============================================================================
// MPS Core Operations
// ============================================================================

/**
 * Apply single-qubit gate to MPS tensor at site `site`.
 * 
 * Tensor A[site] has shape (chi_l, 2, chi_r).
 * Gate G is 2x2.
 * New A'[l, p', r] = sum_p G[p',p] * A[l, p, r]
 * 
 * In-place update in the HBM bank.
 */
void apply_single_qubit_gate_mps(
    cfloat_t* bank_ptr,
    int tensor_offset,   // Byte offset / sizeof(cfloat_t) to tensor start in bank
    int chi_left,
    int chi_right,
    cfloat_t g00, cfloat_t g01,
    cfloat_t g10, cfloat_t g11
) {
    #pragma HLS INLINE off
    
    // A[l, p, r] at index: l * (2 * chi_right) + p * chi_right + r
    SINGLE_GATE_L: for (int l = 0; l < chi_left; l++) {
        SINGLE_GATE_R: for (int r = 0; r < chi_right; r++) {
            #pragma HLS PIPELINE II=2
            
            int idx0 = tensor_offset + l * (2 * chi_right) + 0 * chi_right + r;
            int idx1 = tensor_offset + l * (2 * chi_right) + 1 * chi_right + r;
            
            cfloat_t a0 = bank_ptr[idx0];
            cfloat_t a1 = bank_ptr[idx1];
            
            cfloat_t new_a0 = g00 * a0 + g01 * a1;
            cfloat_t new_a1 = g10 * a0 + g11 * a1;
            
            bank_ptr[idx0] = new_a0;
            bank_ptr[idx1] = new_a1;
        }
    }
}


/**
 * Contract two adjacent MPS tensors into a single theta tensor.
 * 
 * A[site_i]:   (chi_l, 2, chi_m) — left tensor
 * A[site_i+1]: (chi_m, 2, chi_r) — right tensor
 * 
 * theta[l, p_i, p_j, r] = sum_m A_i[l, p_i, m] * A_j[m, p_j, r]
 * 
 * Reshape theta as matrix: (chi_l * 2) x (2 * chi_r)
 * This is what we'll apply the 4x4 gate to and then SVD.
 */
void contract_two_sites(
    cfloat_t* bank_left, int offset_left,
    cfloat_t* bank_right, int offset_right,
    int chi_l, int chi_m, int chi_r
) {
    #pragma HLS INLINE off
    
    // theta[(l*2+pi) , (pj*chi_r+r)] = sum_m A_i[l,pi,m] * A_j[m,pj,r]
    int rows = chi_l * 2;
    int cols = 2 * chi_r;
    
    // Zero theta
    THETA_ZERO: for (int i = 0; i < rows * cols; i++) {
        #pragma HLS PIPELINE II=1
        theta_buf[i] = cfloat_t(0, 0);
    }
    
    // Contract
    CONTRACT_L: for (int l = 0; l < chi_l; l++) {
        CONTRACT_PI: for (int pi = 0; pi < 2; pi++) {
            CONTRACT_M: for (int m = 0; m < chi_m; m++) {
                #pragma HLS PIPELINE II=2
                
                int idx_left = offset_left + l * (2 * chi_m) + pi * chi_m + m;
                cfloat_t a_left = bank_left[idx_left];
                
                CONTRACT_PJ: for (int pj = 0; pj < 2; pj++) {
                    CONTRACT_R: for (int r = 0; r < chi_r; r++) {
                        int idx_right = offset_right + m * (2 * chi_r) + pj * chi_r + r;
                        cfloat_t a_right = bank_right[idx_right];
                        
                        int theta_row = l * 2 + pi;
                        int theta_col = pj * chi_r + r;
                        theta_buf[theta_row * cols + theta_col] += a_left * a_right;
                    }
                }
            }
        }
    }
}


/**
 * Apply 4x4 two-qubit gate to theta tensor.
 * 
 * theta is indexed as (chi_l * 2, 2 * chi_r)
 * Physical indices: pi (rows of 2-blocks), pj (cols of 2-blocks)
 * 
 * new_theta[l*2+pi', pj'*chi_r+r] = 
 *   sum_{pi,pj} gate[pi'*2+pj', pi*2+pj] * theta[l*2+pi, pj*chi_r+r]
 */
void apply_two_qubit_gate_to_theta(
    int chi_l, int chi_r
) {
    #pragma HLS INLINE off
    
    int rows = chi_l * 2;
    int cols = 2 * chi_r;
    
    // Temporary buffer for new theta (re-use U_buf as workspace)
    GATE_ZERO: for (int i = 0; i < rows * cols; i++) {
        #pragma HLS PIPELINE II=1
        U_buf[i] = cfloat_t(0, 0);
    }
    
    // For each (l, r) pair, apply 4x4 gate to the 4-element vector indexed by (pi, pj)
    GATE_L: for (int l = 0; l < chi_l; l++) {
        GATE_R: for (int r = 0; r < chi_r; r++) {
            #pragma HLS PIPELINE II=4
            
            // Extract 4 elements: theta[l*2+pi, pj*chi_r+r] for pi=0,1 pj=0,1
            cfloat_t v[4];
            v[0] = theta_buf[(l * 2 + 0) * cols + 0 * chi_r + r];  // pi=0, pj=0
            v[1] = theta_buf[(l * 2 + 0) * cols + 1 * chi_r + r];  // pi=0, pj=1
            v[2] = theta_buf[(l * 2 + 1) * cols + 0 * chi_r + r];  // pi=1, pj=0
            v[3] = theta_buf[(l * 2 + 1) * cols + 1 * chi_r + r];  // pi=1, pj=1
            
            // Apply gate: w[i] = sum_j gate[i][j] * v[j]
            cfloat_t w[4];
            GATE_I: for (int i = 0; i < 4; i++) {
                #pragma HLS UNROLL
                w[i] = cfloat_t(0, 0);
                GATE_J: for (int j = 0; j < 4; j++) {
                    #pragma HLS UNROLL
                    w[i] += gate_mat[i * 4 + j] * v[j];
                }
            }
            
            // Write back
            U_buf[(l * 2 + 0) * cols + 0 * chi_r + r] = w[0];
            U_buf[(l * 2 + 0) * cols + 1 * chi_r + r] = w[1];
            U_buf[(l * 2 + 1) * cols + 0 * chi_r + r] = w[2];
            U_buf[(l * 2 + 1) * cols + 1 * chi_r + r] = w[3];
        }
    }
    
    // Copy back to theta
    GATE_COPY: for (int i = 0; i < rows * cols; i++) {
        #pragma HLS PIPELINE II=1
        theta_buf[i] = U_buf[i];
    }
}


// ============================================================================
// Truncated SVD — Jacobi One-Sided Method (FPGA-friendly)
// ============================================================================

/**
 * Compute truncated SVD of theta matrix: theta = U * diag(S) * Vt
 * 
 * Input:  theta_buf[M x N] where M = chi_l*2, N = 2*chi_r
 * Output: U_buf[M x K], S_buf[K], Vt_buf[K x N]
 *         where K = min(M, N, chi_max)
 * 
 * Method: Jacobi one-sided SVD
 *   1. Copy theta → work matrix A
 *   2. Iteratively orthogonalize columns of A using Givens rotations
 *   3. Column norms → singular values
 *   4. Normalized columns → U
 *   5. V computed from A^H * U / S
 * 
 * Returns: actual truncated bond dimension K
 */
int truncated_svd(
    int M, int N, int chi_max, real_t svd_cutoff
) {
    #pragma HLS INLINE off
    
    // Work matrix A (copy of theta) stored in U_buf temporarily
    SVD_COPY: for (int i = 0; i < M * N; i++) {
        #pragma HLS PIPELINE II=1
        U_buf[i] = theta_buf[i];
    }
    
    // V accumulator (starts as identity)
    // Using Vt_buf as V storage (will transpose at end)
    SVD_V_INIT: for (int i = 0; i < N * N; i++) {
        #pragma HLS PIPELINE II=1
        Vt_buf[i] = cfloat_t(0, 0);
    }
    SVD_V_DIAG: for (int i = 0; i < N; i++) {
        #pragma HLS PIPELINE II=1
        Vt_buf[i * N + i] = cfloat_t(1, 0);
    }
    
    // Jacobi iterations: orthogonalize columns of A
    SVD_ITER: for (int iter = 0; iter < SVD_MAX_ITER; iter++) {
        #pragma HLS LOOP_TRIPCOUNT min=8 max=64
        
        real_t off_norm = 0;
        
        SVD_COL_I: for (int i = 0; i < N - 1; i++) {
            SVD_COL_J: for (int j = i + 1; j < N; j++) {
                // Compute dot product of columns i and j of A
                cfloat_t dot_ij = cfloat_t(0, 0);
                real_t norm_i = 0, norm_j = 0;
                
                SVD_DOT: for (int k = 0; k < M; k++) {
                    #pragma HLS PIPELINE II=2
                    cfloat_t ai = U_buf[k * N + i];
                    cfloat_t aj = U_buf[k * N + j];
                    // conj(ai) * aj
                    dot_ij += c_conj(ai) * aj;
                    // |ai|^2, |aj|^2
                    norm_i += c_norm_sq(ai);
                    norm_j += c_norm_sq(aj);
                }
                
                real_t abs_dot = c_abs(dot_ij);
                off_norm += abs_dot * abs_dot;
                
                if (abs_dot < SVD_TOL * hls::sqrtf(norm_i * norm_j + 1e-30f)) continue;
                
                // Compute Jacobi rotation angle
                // For complex case: 2x2 Hermitian eigendecomposition
                real_t aa = norm_i;
                real_t bb = norm_j;
                
                real_t tau = (bb - aa) / (2.0f * abs_dot + 1e-30f);
                real_t t = 1.0f / (hls::fabsf(tau) + hls::sqrtf(1.0f + tau * tau));
                if (tau < 0) t = -t;
                
                real_t cs = 1.0f / hls::sqrtf(1.0f + t * t);
                real_t sn = t * cs;
                
                // Phase factor for complex case
                cfloat_t phase;
                if (abs_dot > 1e-30f) {
                    float inv_abs = 1.0f / abs_dot;
                    phase = cfloat_t(dot_ij.re * inv_abs, dot_ij.im * inv_abs);
                } else {
                    phase = cfloat_t(1, 0);
                }
                cfloat_t sn_phase = cfloat_t(sn, 0) * c_conj(phase);
                
                // Apply rotation to columns of A
                SVD_ROT_A: for (int k = 0; k < M; k++) {
                    #pragma HLS PIPELINE II=2
                    cfloat_t ai = U_buf[k * N + i];
                    cfloat_t aj = U_buf[k * N + j];
                    U_buf[k * N + i] = cfloat_t(cs, 0) * ai + sn_phase * aj;
                    U_buf[k * N + j] = cfloat_t(cs, 0) * aj - c_conj(sn_phase) * ai;
                }
                
                // Apply rotation to V
                SVD_ROT_V: for (int k = 0; k < N; k++) {
                    #pragma HLS PIPELINE II=2
                    cfloat_t vi = Vt_buf[k * N + i];
                    cfloat_t vj = Vt_buf[k * N + j];
                    Vt_buf[k * N + i] = cfloat_t(cs, 0) * vi + sn_phase * vj;
                    Vt_buf[k * N + j] = cfloat_t(cs, 0) * vj - c_conj(sn_phase) * vi;
                }
            }
        }
        
        // Check convergence
        if (off_norm < SVD_TOL * SVD_TOL) break;
    }
    
    // Extract singular values (column norms of A)
    int K = (M < N) ? M : N;
    if (K > chi_max) K = chi_max;
    
    SVD_NORMS: for (int j = 0; j < N; j++) {
        #pragma HLS PIPELINE II=2
        real_t norm = 0;
        SVD_NORM_SUM: for (int k = 0; k < M; k++) {
            norm += c_norm_sq(U_buf[k * N + j]);
        }
        S_buf[j] = hls::sqrtf(norm + 1e-30f);
    }
    
    // Sort singular values descending (simple selection sort for small N)
    // Also track permutation for U and V columns
    int perm[MAX_CHI * 2];
    SVD_PERM_INIT: for (int i = 0; i < N; i++) {
        perm[i] = i;
    }
    
    SVD_SORT: for (int i = 0; i < K; i++) {
        int max_idx = i;
        real_t max_val = S_buf[perm[i]];
        SVD_FIND_MAX: for (int j = i + 1; j < N; j++) {
            if (S_buf[perm[j]] > max_val) {
                max_val = S_buf[perm[j]];
                max_idx = j;
            }
        }
        if (max_idx != i) {
            int tmp = perm[i];
            perm[i] = perm[max_idx];
            perm[max_idx] = tmp;
        }
    }
    
    // Apply SVD cutoff: find actual K by discarding small singular values
    real_t total_sq = 0;
    SVD_TOTAL: for (int i = 0; i < K; i++) {
        total_sq += S_buf[perm[i]] * S_buf[perm[i]];
    }
    
    int actual_K = K;
    if (svd_cutoff > 0) {
        real_t discard_sq = 0;
        SVD_CUTOFF: for (int i = K - 1; i > 0; i--) {
            real_t sv = S_buf[perm[i]];
            if (discard_sq + sv * sv > svd_cutoff * svd_cutoff * total_sq) break;
            discard_sq += sv * sv;
            actual_K = i;
        }
    }
    
    // Build final U: normalize columns of A by singular values
    // Overwrite theta_buf with sorted U columns for output
    SVD_BUILD_U: for (int j = 0; j < actual_K; j++) {
        int col = perm[j];
        real_t inv_s = (S_buf[col] > 1e-15f) ? (1.0f / S_buf[col]) : 0.0f;
        SVD_U_COL: for (int i = 0; i < M; i++) {
            #pragma HLS PIPELINE II=1
            // Rewrite U_buf in-place with sorted, normalized columns
            // Use theta_buf as final U storage
            theta_buf[i * actual_K + j] = U_buf[i * N + col] * inv_s;
        }
    }
    
    // Now theta_buf holds U[M x actual_K]
    // Copy to U_buf properly
    SVD_COPY_U: for (int i = 0; i < M * actual_K; i++) {
        #pragma HLS PIPELINE II=1
        U_buf[i] = theta_buf[i];
    }
    
    // Reorder S
    real_t S_sorted[MAX_CHI * 2];
    SVD_SORT_S: for (int i = 0; i < actual_K; i++) {
        S_sorted[i] = S_buf[perm[i]];
    }
    SVD_COPY_S: for (int i = 0; i < actual_K; i++) {
        S_buf[i] = S_sorted[i];
    }
    
    // Build Vt (conjugate transpose of sorted V columns)
    // V is stored in Vt_buf[N x N], we need columns perm[0..actual_K-1]
    // Vt[j, k] = conj(V[k, perm[j]])
    // Use site_buf as temporary
    SVD_BUILD_VT: for (int j = 0; j < actual_K; j++) {
        int col = perm[j];
        SVD_VT_ROW: for (int k = 0; k < N; k++) {
            #pragma HLS PIPELINE II=1
            site_buf[j * N + k] = c_conj(Vt_buf[k * N + col]);
        }
    }
    
    // Copy sorted Vt back
    SVD_COPY_VT: for (int i = 0; i < actual_K * N; i++) {
        #pragma HLS PIPELINE II=1
        Vt_buf[i] = site_buf[i];
    }
    
    return actual_K;
}


/**
 * After SVD: split theta back into two MPS tensors.
 * 
 * Absorb singular values into the left tensor (left-canonical form):
 *   A_left[l, pi, m]  = U[l*2+pi, m] * S[m]
 *   A_right[m, pj, r] = Vt[m, pj*chi_r+r]
 * 
 * Write back to HBM banks.
 */
void split_and_write_back(
    cfloat_t* bank_left, int offset_left,
    cfloat_t* bank_right, int offset_right,
    int chi_l, int new_chi_m, int chi_r
) {
    #pragma HLS INLINE off
    
    // Write left tensor: A_left[l, pi, m] = U[l*2+pi, m] * S[m]
    SPLIT_LEFT: for (int l = 0; l < chi_l; l++) {
        for (int pi = 0; pi < 2; pi++) {
            for (int m = 0; m < new_chi_m; m++) {
                #pragma HLS PIPELINE II=1
                int u_row = l * 2 + pi;
                cfloat_t u_val = U_buf[u_row * new_chi_m + m];
                cfloat_t s_val = cfloat_t(S_buf[m], 0);
                int idx = offset_left + l * (2 * new_chi_m) + pi * new_chi_m + m;
                bank_left[idx] = u_val * s_val;
            }
        }
    }
    
    // Write right tensor: A_right[m, pj, r] = Vt[m, pj*chi_r+r]
    SPLIT_RIGHT: for (int m = 0; m < new_chi_m; m++) {
        for (int pj = 0; pj < 2; pj++) {
            for (int r = 0; r < chi_r; r++) {
                #pragma HLS PIPELINE II=1
                int vt_col = pj * chi_r + r;
                cfloat_t vt_val = Vt_buf[m * (2 * chi_r) + vt_col];
                int idx = offset_right + m * (2 * chi_r) + pj * chi_r + r;
                bank_right[idx] = vt_val;
            }
        }
    }
}


// ============================================================================
// Top-Level Kernel
// ============================================================================

extern "C" {

/**
 * MPS Quantum Simulator Kernel
 * 
 * HBM Banks 0-15: Store MPS tensor data
 *   - Site i → bank (i % 16)
 *   - Each bank can hold multiple site tensors at different offsets
 *   
 * gate_sequence: Encoded gate instructions (WORDS_PER_GATE ints per gate)
 * mps_metadata:  Per-site metadata [chi_left, chi_right, bank_id, offset] × num_qubits
 * num_gates:     Number of gates to execute
 * num_qubits:    Number of qubits in the MPS chain
 * chi_max:       Maximum bond dimension (truncation threshold)
 * updated_metadata: Output — updated chi values after two-qubit gates
 */
void quantum_mps_simulator_kernel(
    cfloat_t* bank0,   cfloat_t* bank1,   cfloat_t* bank2,   cfloat_t* bank3,
    cfloat_t* bank4,   cfloat_t* bank5,   cfloat_t* bank6,   cfloat_t* bank7,
    cfloat_t* bank8,   cfloat_t* bank9,   cfloat_t* bank10,  cfloat_t* bank11,
    cfloat_t* bank12,  cfloat_t* bank13,  cfloat_t* bank14,  cfloat_t* bank15,
    int* gate_sequence,
    int* mps_metadata,
    int* updated_metadata,
    int num_gates,
    int num_qubits,
    int chi_max
) {
    // ======== AXI Master Interfaces (16 HBM + 3 control buffers) ========
    #pragma HLS INTERFACE m_axi port=bank0   offset=slave bundle=bank0
    #pragma HLS INTERFACE m_axi port=bank1   offset=slave bundle=bank1
    #pragma HLS INTERFACE m_axi port=bank2   offset=slave bundle=bank2
    #pragma HLS INTERFACE m_axi port=bank3   offset=slave bundle=bank3
    #pragma HLS INTERFACE m_axi port=bank4   offset=slave bundle=bank4
    #pragma HLS INTERFACE m_axi port=bank5   offset=slave bundle=bank5
    #pragma HLS INTERFACE m_axi port=bank6   offset=slave bundle=bank6
    #pragma HLS INTERFACE m_axi port=bank7   offset=slave bundle=bank7
    #pragma HLS INTERFACE m_axi port=bank8   offset=slave bundle=bank8
    #pragma HLS INTERFACE m_axi port=bank9   offset=slave bundle=bank9
    #pragma HLS INTERFACE m_axi port=bank10  offset=slave bundle=bank10
    #pragma HLS INTERFACE m_axi port=bank11  offset=slave bundle=bank11
    #pragma HLS INTERFACE m_axi port=bank12  offset=slave bundle=bank12
    #pragma HLS INTERFACE m_axi port=bank13  offset=slave bundle=bank13
    #pragma HLS INTERFACE m_axi port=bank14  offset=slave bundle=bank14
    #pragma HLS INTERFACE m_axi port=bank15  offset=slave bundle=bank15
    
    #pragma HLS INTERFACE m_axi port=gate_sequence    offset=slave bundle=gmem_ctrl
    #pragma HLS INTERFACE m_axi port=mps_metadata     offset=slave bundle=gmem_ctrl
    #pragma HLS INTERFACE m_axi port=updated_metadata  offset=slave bundle=gmem_meta
    
    // ======== AXI-Lite Control ========
    #pragma HLS INTERFACE s_axilite port=bank0   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank1   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank2   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank3   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank4   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank5   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank6   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank7   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank8   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank9   bundle=control
    #pragma HLS INTERFACE s_axilite port=bank10  bundle=control
    #pragma HLS INTERFACE s_axilite port=bank11  bundle=control
    #pragma HLS INTERFACE s_axilite port=bank12  bundle=control
    #pragma HLS INTERFACE s_axilite port=bank13  bundle=control
    #pragma HLS INTERFACE s_axilite port=bank14  bundle=control
    #pragma HLS INTERFACE s_axilite port=bank15  bundle=control
    #pragma HLS INTERFACE s_axilite port=gate_sequence    bundle=control
    #pragma HLS INTERFACE s_axilite port=mps_metadata     bundle=control
    #pragma HLS INTERFACE s_axilite port=updated_metadata bundle=control
    #pragma HLS INTERFACE s_axilite port=num_gates   bundle=control
    #pragma HLS INTERFACE s_axilite port=num_qubits  bundle=control
    #pragma HLS INTERFACE s_axilite port=chi_max     bundle=control
    #pragma HLS INTERFACE s_axilite port=return      bundle=control
    
    // ======== Load MPS metadata into local arrays ========
    // Metadata per site: [chi_left, chi_right, bank_id, offset_in_bank]
    int local_chi_left[MAX_QUBITS];
    int local_chi_right[MAX_QUBITS];
    int local_bank_id[MAX_QUBITS];
    int local_offset[MAX_QUBITS];
    
    #pragma HLS ARRAY_PARTITION variable=local_chi_left   complete dim=0
    #pragma HLS ARRAY_PARTITION variable=local_chi_right  complete dim=0
    #pragma HLS ARRAY_PARTITION variable=local_bank_id    complete dim=0
    #pragma HLS ARRAY_PARTITION variable=local_offset     complete dim=0
    
    LOAD_META: for (int i = 0; i < num_qubits; i++) {
        #pragma HLS PIPELINE II=1
        local_chi_left[i]  = mps_metadata[i * 4 + 0];
        local_chi_right[i] = mps_metadata[i * 4 + 1];
        local_bank_id[i]   = mps_metadata[i * 4 + 2];
        local_offset[i]    = mps_metadata[i * 4 + 3];
    }
    
    // ======== Process Gate Sequence ========
    GATE_LOOP: for (int g = 0; g < num_gates; g++) {
        #pragma HLS LOOP_TRIPCOUNT min=1 max=500
        
        int base = g * WORDS_PER_GATE;
        int gate_type = gate_sequence[base + 0];
        int q0        = gate_sequence[base + 1];
        int q1        = gate_sequence[base + 2];
        // q2 at base+3 for future 3-qubit decomposed gates
        real_t param0 = *((real_t*)&gate_sequence[base + 4]);
        real_t param1 = *((real_t*)&gate_sequence[base + 5]);
        real_t param2 = *((real_t*)&gate_sequence[base + 6]);
        int local_chi_max = gate_sequence[base + 7];
        real_t svd_cutoff = *((real_t*)&gate_sequence[base + 8]);
        
        if (local_chi_max <= 0) local_chi_max = chi_max;
        if (svd_cutoff <= 0) svd_cutoff = 1e-10f;
        
        // Determine if single-qubit or two-qubit gate
        bool is_two_qubit = (gate_type >= GATE_CX && gate_type <= GATE_DCX && gate_type != GATE_CCX);
        // CCX is decomposed on the host side before reaching kernel
        
        if (!is_two_qubit) {
            // ====== SINGLE-QUBIT GATE ======
            build_single_gate_matrix(gate_type, param0, param1, param2);
            
            int site = q0;
            int bank = local_bank_id[site];
            int offset = local_offset[site];
            int chi_l = local_chi_left[site];
            int chi_r = local_chi_right[site];
            
            cfloat_t* bptr = get_bank_ptr(bank,
                bank0, bank1, bank2, bank3, bank4, bank5, bank6, bank7,
                bank8, bank9, bank10, bank11, bank12, bank13, bank14, bank15);
            
            apply_single_qubit_gate_mps(
                bptr, offset, chi_l, chi_r,
                gate_mat[0], gate_mat[1], gate_mat[2], gate_mat[3]
            );
            
        } else {
            // ====== TWO-QUBIT GATE ======
            // q0 and q1 must be adjacent (host ensures this via SWAP insertion)
            int site_l = (q0 < q1) ? q0 : q1;
            int site_r = site_l + 1;
            
            build_two_qubit_gate_matrix(gate_type, param0, param1, param2);
            
            // Get tensor info
            int bank_l  = local_bank_id[site_l];
            int off_l   = local_offset[site_l];
            int chi_l   = local_chi_left[site_l];
            int chi_m   = local_chi_right[site_l];   // = local_chi_left[site_r]
            int bank_r  = local_bank_id[site_r];
            int off_r   = local_offset[site_r];
            int chi_r   = local_chi_right[site_r];
            
            cfloat_t* bptr_l = get_bank_ptr(bank_l,
                bank0, bank1, bank2, bank3, bank4, bank5, bank6, bank7,
                bank8, bank9, bank10, bank11, bank12, bank13, bank14, bank15);
            
            cfloat_t* bptr_r = get_bank_ptr(bank_r,
                bank0, bank1, bank2, bank3, bank4, bank5, bank6, bank7,
                bank8, bank9, bank10, bank11, bank12, bank13, bank14, bank15);
            
            // 1. Contract two adjacent tensors → theta
            contract_two_sites(bptr_l, off_l, bptr_r, off_r, chi_l, chi_m, chi_r);
            
            // 2. Apply 4x4 gate to theta
            // If q0 > q1, we need to swap physical indices before/after gate
            if (q0 > q1) {
                // Swap columns in gate matrix (swap target/control)
                // Permute |00>,|01>,|10>,|11> → |00>,|10>,|01>,|11>
                cfloat_t tmp_gate[16];
                int swap_perm[4] = {0, 2, 1, 3};
                for (int i = 0; i < 4; i++) {
                    for (int j = 0; j < 4; j++) {
                        tmp_gate[swap_perm[i] * 4 + swap_perm[j]] = gate_mat[i * 4 + j];
                    }
                }
                for (int i = 0; i < 16; i++) gate_mat[i] = tmp_gate[i];
            }
            
            apply_two_qubit_gate_to_theta(chi_l, chi_r);
            
            // 3. SVD split with truncation
            int M = chi_l * 2;
            int N = 2 * chi_r;
            int new_chi_m = truncated_svd(M, N, local_chi_max, svd_cutoff);
            
            // 4. Write back split tensors to HBM
            split_and_write_back(bptr_l, off_l, bptr_r, off_r, chi_l, new_chi_m, chi_r);
            
            // 5. Update metadata
            local_chi_right[site_l] = new_chi_m;
            local_chi_left[site_r]  = new_chi_m;
        }
    }
    
    // ======== Write updated metadata back ========
    WRITE_META: for (int i = 0; i < num_qubits; i++) {
        #pragma HLS PIPELINE II=1
        updated_metadata[i * 4 + 0] = local_chi_left[i];
        updated_metadata[i * 4 + 1] = local_chi_right[i];
        updated_metadata[i * 4 + 2] = local_bank_id[i];
        updated_metadata[i * 4 + 3] = local_offset[i];
    }
}

} // extern "C"