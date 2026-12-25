"""
Unified 5-bit Quantum ALU Architecture, Verification, and Rendering Suite
==========================================================================
Academic Edition: Custom Parallel-Prefix Reversible Carry-Lookahead Adder
Integrated into a Reversible Quantum ALU with Automated Multi-Tier Renderer.

Bug fixes applied:
  1. compute_carries: P_0..P_4 now stored in anc[5..9]; anc[4] reserved for C_4.
     P_0 computed into anc[5] via cx instead of mutating b[0] in-place.
  2. compute_carries: removed in-place b[0] mutation for P_0 & C_0 term.
  3. uncompute_carries: symmetric uncompute for all P_i ancillas including P_0.
  4. cmp_path: a[3]/a[4] replaced with anc[3]/anc[4] as scratch qubits.
  5. inc_path: cout parameter documented as qubit (cout[0]), consistent with call sites.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator
from qiskit.visualization import circuit_drawer

# ── Register Configuration Constants ───────────────────────────────────────
N    = 5    # ALU data path width (bits)
NOP  = 4    # Opcode register width

OP_NAMES = {
    0b0000: "AND",  0b0001: "OR",   0b0010: "XOR",  0b0011: "NAND",
    0b0100: "NOR",  0b0101: "XNOR", 0b0110: "ADD",  0b0111: "SUB",
    0b1000: "INC",  0b1001: "DEC",  0b1010: "SHL",  0b1011: "SHR",
    0b1100: "PASSA",0b1101: "PASSB",0b1110: "CMP",
}

_LIGHT_STYLE = {
    'backgroundcolor': '#ffffff',
    'textcolor':       '#000000',
    'gatetextcolor':   '#ffffff',
    'subtextcolor':    '#555555',
    'linecolor':       '#000000',
    'creglinecolor':   '#777777',
    'gatefacecolor':   '#002d62',
    'barrierfacecolor':'#dddddd',
}

# ═══════════════════════════════════════════════════════════════════════════
# Ancilla Layout (10 qubits total)
# ─────────────────────────────────────────────────────────────────────────
# anc[0]  : C_0 (= cin, gated by sel)
# anc[1]  : C_1
# anc[2]  : C_2
# anc[3]  : C_3  |  also used as scratch in cmp_path (safe: non-overlapping ops)
# anc[4]  : C_4  |  also used as scratch in cmp_path (safe: non-overlapping ops)
# anc[5]  : P_0 = A_0 ^ B_0
# anc[6]  : P_1 = A_1 ^ B_1
# anc[7]  : P_2 = A_2 ^ B_2
# anc[8]  : P_3 = A_3 ^ B_3
# anc[9]  : P_4 = A_4 ^ B_4
# ═══════════════════════════════════════════════════════════════════════════

def _make_registers():
    a    = QuantumRegister(N,   'a')
    b    = QuantumRegister(N,   'b')
    op   = QuantumRegister(NOP, 'op')
    cin  = QuantumRegister(1,   'cin')
    out  = QuantumRegister(N,   'out')
    cout = QuantumRegister(1,   'cout')
    flag = QuantumRegister(1,   'flag')
    anc  = QuantumRegister(10,  'anc')
    sel  = QuantumRegister(1,   'sel')
    return a, b, op, cin, out, cout, flag, anc, sel


def _init_inputs(qc, a, b, op, cin, a_val, b_val, opcode, cin_val):
    for i in range(N):
        if (a_val >> i) & 1: qc.x(a[i])
    for i in range(N):
        if (b_val >> i) & 1: qc.x(b[i])
    for i in range(NOP):
        if (opcode >> i) & 1: qc.x(op[i])
    if cin_val:
        qc.x(cin[0])


def set_sel(qc, op, sel, opcode_val):
    for bit in range(NOP):
        if not ((opcode_val >> bit) & 1): qc.x(op[bit])
    qc.mcx([op[i] for i in range(NOP)], sel)
    for bit in range(NOP):
        if not ((opcode_val >> bit) & 1): qc.x(op[bit])

unset_sel = set_sel


# ═══════════════════════════════════════════════════════════════════════════
# Reversible Carry-Lookahead Core Engine
# ═══════════════════════════════════════════════════════════════════════════

def compute_carries(qc, sel, a, b, cin, cout, anc):
    """
    Computes lookahead carries C_0..C_4 into anc[0..4] and final cout.
    Propagate terms P_i = A_i ^ B_i stored in anc[5..9].
    No input register (a, b, cin) is mutated.

    Ancilla assignments:
        anc[0..4]  : carry bits C_0..C_4
        anc[5..9]  : propagate bits P_0..P_4
    """
    # ── Propagate terms P_i = A_i ^ B_i → anc[5+i] ──────────────────────
    for i in range(N):
        qc.cx(a[i], anc[5 + i])
        qc.cx(b[i], anc[5 + i])

    # ── C_0 = Cin (gated) ─────────────────────────────────────────────────
    qc.ccx(sel, cin[0], anc[0])

    # ── C_1 = G_0 | (P_0 & C_0) ──────────────────────────────────────────
    # G_0 = A_0 & B_0
    qc.mcx([sel, a[0], b[0]], anc[1])
    # P_0 & C_0  (P_0 = anc[5])
    qc.mcx([sel, anc[5], anc[0]], anc[1])

    # ── C_2 = G_1 | (P_1 & C_1) ──────────────────────────────────────────
    qc.mcx([sel, a[1], b[1]], anc[2])
    qc.mcx([sel, anc[6], anc[1]], anc[2])

    # ── C_3 = G_2 | (P_2 & C_2) ──────────────────────────────────────────
    qc.mcx([sel, a[2], b[2]], anc[3])
    qc.mcx([sel, anc[7], anc[2]], anc[3])

    # ── C_4 = G_3 | (P_3 & C_3) ──────────────────────────────────────────
    qc.mcx([sel, a[3], b[3]], anc[4])
    qc.mcx([sel, anc[8], anc[3]], anc[4])

    # ── Cout = G_4 | (P_4 & C_4) ─────────────────────────────────────────
    qc.mcx([sel, a[4], b[4]], cout[0])
    qc.mcx([sel, anc[9], anc[4]], cout[0])


def uncompute_carries(qc, sel, a, b, cin, anc):
    """
    Exact mirror-reverse of compute_carries (excluding cout lines).
    Restores anc[0..9] to |0>.
    """
    # ── Undo C_4 ──────────────────────────────────────────────────────────
    qc.mcx([sel, anc[8], anc[3]], anc[4])
    qc.mcx([sel, a[3], b[3]], anc[4])

    # ── Undo C_3 ──────────────────────────────────────────────────────────
    qc.mcx([sel, anc[7], anc[2]], anc[3])
    qc.mcx([sel, a[2], b[2]], anc[3])

    # ── Undo C_2 ──────────────────────────────────────────────────────────
    qc.mcx([sel, anc[6], anc[1]], anc[2])
    qc.mcx([sel, a[1], b[1]], anc[2])

    # ── Undo C_1 ──────────────────────────────────────────────────────────
    qc.mcx([sel, anc[5], anc[0]], anc[1])
    qc.mcx([sel, a[0], b[0]], anc[1])

    # ── Undo C_0 ──────────────────────────────────────────────────────────
    qc.ccx(sel, cin[0], anc[0])

    # ── Undo propagate terms (reverse order) ─────────────────────────────
    for i in reversed(range(N)):
        qc.cx(b[i], anc[5 + i])
        qc.cx(a[i], anc[5 + i])


# ═══════════════════════════════════════════════════════════════════════════
# Arithmetic Circuit Paths
# ═══════════════════════════════════════════════════════════════════════════

def add_path(qc, sel, a, b, cin, out, cout, anc):
    compute_carries(qc, sel, a, b, cin, cout, anc)
    # S_i = A_i ^ B_i ^ C_i
    for i in range(N):
        qc.ccx(sel, a[i], out[i])
        qc.ccx(sel, b[i], out[i])
        qc.ccx(sel, anc[i], out[i])
    uncompute_carries(qc, sel, a, b, cin, anc)


def sub_path(qc, sel, a, b, cin, out, cout, anc):
    # Two's complement subtraction: A - B = A + (~B) + 1
    # Temporarily flip b and cin under sel guard
    for i in range(N): qc.cx(sel, b[i])
    qc.cx(sel, cin[0])

    compute_carries(qc, sel, a, b, cin, cout, anc)
    for i in range(N):
        qc.ccx(sel, a[i], out[i])
        qc.ccx(sel, b[i], out[i])
        qc.ccx(sel, anc[i], out[i])

    # Uncompute cout: SUB does not expose carry-out.
    # Mirror the two cout gates from compute_carries (b[i] still flipped here).
    qc.mcx([sel, anc[9], anc[4]], cout[0])   # undo P_4 & C_4 term
    qc.mcx([sel, a[4], b[4]], cout[0])        # undo G_4 term

    uncompute_carries(qc, sel, a, b, cin, anc)

    # Restore b and cin
    qc.cx(sel, cin[0])
    for i in range(N): qc.cx(sel, b[i])


# ── Bitwise Logical Paths ──────────────────────────────────────────────────

def and_path(qc, sel, a, b, out):
    for i in range(N): qc.mcx([sel, a[i], b[i]], out[i])

def or_path(qc, sel, a, b, out, anc):
    for i in range(N):
        qc.cx(a[i], anc[i])
        qc.cx(b[i], anc[i])
        qc.ccx(a[i], b[i], anc[i])
        qc.ccx(sel, anc[i], out[i])
        qc.ccx(a[i], b[i], anc[i])
        qc.cx(b[i], anc[i])
        qc.cx(a[i], anc[i])

def xor_path(qc, sel, a, b, out, anc):
    for i in range(N):
        qc.cx(a[i], anc[i])
        qc.cx(b[i], anc[i])
        qc.ccx(sel, anc[i], out[i])
        qc.cx(b[i], anc[i])
        qc.cx(a[i], anc[i])

def nand_path(qc, sel, a, b, out):
    for i in range(N):
        qc.cx(sel, out[i])
        qc.mcx([sel, a[i], b[i]], out[i])

def nor_path(qc, sel, a, b, out, anc):
    for i in range(N): qc.cx(sel, out[i])
    or_path(qc, sel, a, b, out, anc)

def xnor_path(qc, sel, a, b, out, anc):
    for i in range(N): qc.cx(sel, out[i])
    xor_path(qc, sel, a, b, out, anc)

def inc_path(qc, sel, a, out, cout_qubit, anc):
    """
    cout_qubit: single qubit (pass cout[0] from caller).
    Uses anc[0..4] as carry chain; anc[5..9] untouched.
    """
    qc.cx(sel, anc[0])
    for i in range(N - 1):
        qc.mcx([sel, a[i], anc[i]], anc[i + 1])
    for i in range(N):
        qc.ccx(sel, a[i], out[i])
        qc.ccx(sel, anc[i], out[i])
    qc.mcx([sel, a[4], anc[4]], cout_qubit)
    for i in reversed(range(N - 1)):
        qc.mcx([sel, a[i], anc[i]], anc[i + 1])
    qc.cx(sel, anc[0])

def dec_path(qc, sel, a, out, anc):
    qc.cx(sel, anc[0])
    for i in range(N - 1):
        qc.x(a[i])
        qc.mcx([sel, a[i], anc[i]], anc[i + 1])
        qc.x(a[i])
    for i in range(N):
        qc.ccx(sel, a[i], out[i])
        qc.ccx(sel, anc[i], out[i])
    for i in reversed(range(N - 1)):
        qc.x(a[i])
        qc.mcx([sel, a[i], anc[i]], anc[i + 1])
        qc.x(a[i])
    qc.cx(sel, anc[0])

def shl_path(qc, sel, a, out):
    for i in range(N - 1): qc.ccx(sel, a[i], out[i + 1])

def shr_path(qc, sel, a, out):
    for i in range(N - 1): qc.ccx(sel, a[i + 1], out[i])

def passa_path(qc, sel, a, out):
    for i in range(N): qc.ccx(sel, a[i], out[i])

def passb_path(qc, sel, b, out):
    for i in range(N): qc.ccx(sel, b[i], out[i])

def cmp_path(qc, sel, a, b, flag, anc):
    """
    Compares A == B across all 5 bits.
    Uses anc[0..4] as scratch; a and b registers are not mutated.

    Strategy:
        anc[i] = ~(A_i ^ B_i)  for i in 0..2   (XNOR per bit, into anc[0..2])
        anc[3] = anc[0] & anc[1]                (partial equality)
        anc[4] = ~(A_3 ^ B_3)                   (XNOR for bit 3, scratch)
        anc[9] = ~(A_4 ^ B_4)                   (XNOR for bit 4, uses free anc[9])
        flag   = sel & anc[3] & anc[2] & anc[4] & anc[9]
    All ancillas uncomputed after flag is set.
    """
    # ── XNOR for bits 0..2 → anc[0..2] ──────────────────────────────────
    for i in range(3):
        qc.cx(sel, anc[i])       # anc[i] = 1
        qc.ccx(sel, a[i], anc[i])  # flip if a[i]=1 → anc[i] = ~a[i] (under sel)
        qc.ccx(sel, b[i], anc[i])  # flip if b[i]=1

    # ── Partial AND: anc[3] = anc[0] & anc[1] ────────────────────────────
    qc.mcx([sel, anc[0], anc[1]], anc[3])

    # ── XNOR for bit 3 → anc[4] ──────────────────────────────────────────
    qc.cx(sel, anc[4])
    qc.ccx(sel, a[3], anc[4])
    qc.ccx(sel, b[3], anc[4])

    # ── XNOR for bit 4 → anc[9] (free ancilla in carry engine's P range) ─
    qc.cx(sel, anc[9])
    qc.ccx(sel, a[4], anc[9])
    qc.ccx(sel, b[4], anc[9])

    # ── Set flag if all 5 bits equal ──────────────────────────────────────
    qc.mcx([sel, anc[3], anc[2], anc[4], anc[9]], flag)

    # ── Uncompute in reverse order ────────────────────────────────────────
    qc.cx(sel, anc[9])
    qc.ccx(sel, b[4], anc[9])
    qc.ccx(sel, a[4], anc[9])

    qc.cx(sel, anc[4])
    qc.ccx(sel, b[3], anc[4])
    qc.ccx(sel, a[3], anc[4])

    qc.mcx([sel, anc[0], anc[1]], anc[3])

    for i in reversed(range(3)):
        qc.ccx(sel, b[i], anc[i])
        qc.ccx(sel, a[i], anc[i])
        qc.cx(sel, anc[i])


def _apply_all_paths(qc, a, b, op, cin, out, cout, flag, anc, sel):
    for opcode_val, name in OP_NAMES.items():
        qc.barrier(label=name)
        set_sel(qc, op, sel[0], opcode_val)

        if   name == "AND":   and_path(qc,  sel[0], a, b, out)
        elif name == "OR":    or_path(qc,   sel[0], a, b, out, anc)
        elif name == "XOR":   xor_path(qc,  sel[0], a, b, out, anc)
        elif name == "NAND":  nand_path(qc, sel[0], a, b, out)
        elif name == "NOR":   nor_path(qc,  sel[0], a, b, out, anc)
        elif name == "XNOR":  xnor_path(qc, sel[0], a, b, out, anc)
        elif name == "ADD":   add_path(qc,  sel[0], a, b, cin, out, cout, anc)
        elif name == "SUB":   sub_path(qc,  sel[0], a, b, cin, out, cout, anc)
        elif name == "INC":   inc_path(qc,  sel[0], a, out, cout[0], anc)
        elif name == "DEC":   dec_path(qc,  sel[0], a, out, anc)
        elif name == "SHL":   shl_path(qc,  sel[0], a, out)
        elif name == "SHR":   shr_path(qc,  sel[0], a, out)
        elif name == "PASSA": passa_path(qc, sel[0], a, out)
        elif name == "PASSB": passb_path(qc, sel[0], b, out)
        elif name == "CMP":   cmp_path(qc,  sel[0], a, b, flag[0], anc)

        unset_sel(qc, op, sel[0], opcode_val)


# ═══════════════════════════════════════════════════════════════════════════
# Classical Verification Engine
# ═══════════════════════════════════════════════════════════════════════════

def classical_expected(a, b, op, cin=0):
    M = 0x1F
    if op == 0b0000: return a & b,           0, 0
    if op == 0b0001: return a | b,           0, 0
    if op == 0b0010: return a ^ b,           0, 0
    if op == 0b0011: return (~(a & b)) & M,  0, 0
    if op == 0b0100: return (~(a | b)) & M,  0, 0
    if op == 0b0101: return (~(a ^ b)) & M,  0, 0
    if op == 0b0110:
        s = a + b + cin; return s & M, (s >> 5) & 1, 0
    if op == 0b0111:
        s = a - b;       return s & M, 0, 0
    if op == 0b1000:
        s = a + 1;       return s & M, (s >> 5) & 1, 0
    if op == 0b1001: return (a - 1) & M,    0, 0
    if op == 0b1010: return (a << 1) & M,   0, 0
    if op == 0b1011: return (a >> 1) & M,   0, 0
    if op == 0b1100: return a,              0, 0
    if op == 0b1101: return b,              0, 0
    if op == 0b1110: return 0,              0, (1 if a == b else 0)
    return 0, 0, 0


def run_simulation_tests():
    print("\n" + "="*60 + "\nRUNNING CUSTOM PARALLEL-PREFIX ALU TESTS\n" + "="*60)

    sim = AerSimulator(method='matrix_product_state')

    test_cases = [
        (11,  7, 0b0110, 1, "ADD (11 + 7 + 1 = 19)"),
        (28,  4, 0b0110, 0, "ADD (28 + 4 = 32, overflow)"),
        (22,  6, 0b0111, 0, "SUB (22 - 6 = 16)"),
        ( 5,  3, 0b0000, 0, "AND (5 & 3 = 1)"),
        ( 5,  3, 0b0001, 0, "OR  (5 | 3 = 7)"),
        ( 5,  3, 0b0010, 0, "XOR (5 ^ 3 = 6)"),
        ( 7,  7, 0b1110, 0, "CMP (7 == 7, flag=1)"),
        ( 7,  3, 0b1110, 0, "CMP (7 != 3, flag=0)"),
        (15,  0, 0b1000, 0, "INC (15 + 1 = 16)"),
        (31,  0, 0b1000, 0, "INC (31 + 1 = 0, overflow)"),
        ( 8,  0, 0b1001, 0, "DEC (8 - 1 = 7)"),
        ( 3,  0, 0b1010, 0, "SHL (3 << 1 = 6)"),
        ( 6,  0, 0b1011, 0, "SHR (6 >> 1 = 3)"),
        (13,  9, 0b1100, 0, "PASSA (pass a=13)"),
        (13,  9, 0b1101, 0, "PASSB (pass b=9)"),
    ]

    passed = 0
    failed = 0

    for a_val, b_val, opcode, cin_val, label in test_cases:
        a, b, op, cin, out, cout, flag, anc, sel = _make_registers()
        creg = ClassicalRegister(7, 'c')
        qc = QuantumCircuit(a, b, op, cin, out, cout, flag, anc, sel, creg)

        _init_inputs(qc, a, b, op, cin, a_val, b_val, opcode, cin_val)
        _apply_all_paths(qc, a, b, op, cin, out, cout, flag, anc, sel)

        qc.measure(out,  creg[0:5])
        qc.measure(cout, creg[5])
        qc.measure(flag, creg[6])

        compiled_qc = transpile(qc, sim)
        counts = sim.run(compiled_qc, shots=1).result().get_counts()
        state = list(counts.keys())[0].replace(" ", "")

        got_flag = int(state[0])
        got_cout = int(state[1])
        got_out  = int(state[2:], 2)

        exp_out, exp_cout, exp_flag = classical_expected(a_val, b_val, opcode, cin_val)
        ok = (got_out == exp_out and got_cout == exp_cout and got_flag == exp_flag)

        status = '✓ PASS' if ok else '✗ FAIL'
        if ok: passed += 1
        else:  failed += 1

        print(f"[{status}] {label}")
        if not ok:
            print(f"         Expected: OUT={exp_out:2d} ({exp_out:05b}), COUT={exp_cout}, FLAG={exp_flag}")
            print(f"         Got:      OUT={got_out:2d} ({got_out:05b}), COUT={got_cout}, FLAG={got_flag}")

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(test_cases)} tests")
    print(f"{'='*60}")


# ═══════════════════════════════════════════════════════════════════════════
# Automated Imaging Rendering Engine
# ═══════════════════════════════════════════════════════════════════════════

def generate_schematics(output_dir="custom_lookahead_schematics"):
    """Generates master architecture layout and isolated per-operation circuit diagrams."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"\nInitializing Automated Rendering Engine inside: '{output_dir}/'")

    ma, mb, mop, mcin, mout, mcout, mflag, manc, msel = _make_registers()
    master_qc = QuantumCircuit(ma, mb, mop, mcin, mout, mcout, mflag, manc, msel)
    _apply_all_paths(master_qc, ma, mb, mop, mcin, mout, mcout, mflag, manc, msel)

    master_path = os.path.join(output_dir, "00_MASTER_LOOKAHEAD_ALU_ARCHITECTURE.png")
    fig_master = circuit_drawer(master_qc, output='mpl', style=_LIGHT_STYLE, scale=0.45)
    fig_master.savefig(master_path, bbox_inches='tight', dpi=200)
    plt.close(fig_master)
    print(f" [✓] Completed Master View: {master_path}")

    print("\n -> Rendering Isolated Component Slices for Appendix...")
    for opcode_val, name in OP_NAMES.items():
        a, b, op, cin, out, cout, flag, anc, sel = _make_registers()
        qc = QuantumCircuit(a, b, op, cin, out, cout, flag, anc, sel)

        set_sel(qc, op, sel[0], opcode_val)
        qc.barrier(label=f"START_{name}")

        if   name == "AND":   and_path(qc,  sel[0], a, b, out)
        elif name == "OR":    or_path(qc,   sel[0], a, b, out, anc)
        elif name == "XOR":   xor_path(qc,  sel[0], a, b, out, anc)
        elif name == "NAND":  nand_path(qc, sel[0], a, b, out)
        elif name == "NOR":   nor_path(qc,  sel[0], a, b, out, anc)
        elif name == "XNOR":  xnor_path(qc, sel[0], a, b, out, anc)
        elif name == "ADD":   add_path(qc,  sel[0], a, b, cin, out, cout, anc)
        elif name == "SUB":   sub_path(qc,  sel[0], a, b, cin, out, cout, anc)
        elif name == "INC":   inc_path(qc,  sel[0], a, out, cout[0], anc)
        elif name == "DEC":   dec_path(qc,  sel[0], a, out, anc)
        elif name == "SHL":   shl_path(qc,  sel[0], a, out)
        elif name == "SHR":   shr_path(qc,  sel[0], a, out)
        elif name == "PASSA": passa_path(qc, sel[0], a, out)
        elif name == "PASSB": passb_path(qc, sel[0], b, out)
        elif name == "CMP":   cmp_path(qc,  sel[0], a, b, flag[0], anc)

        qc.barrier(label=f"END_{name}")
        unset_sel(qc, op, sel[0], opcode_val)

        file_path = os.path.join(output_dir, f"appendix_lookahead_op_{opcode_val:04b}_{name}.png")
        fig = circuit_drawer(qc, output='mpl', style=_LIGHT_STYLE, plot_barriers=True)
        fig.savefig(file_path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f"  [✓] Rendered Appendix File: {file_path}")


if __name__ == "__main__":
    run_simulation_tests()
    generate_schematics()
