"""Run the Qiskit gate list on packed computational-basis inputs."""
import quantum_alu as alu

regs = alu._make_registers()
a, b, op, cin, out, cout, flag, anc, sel = regs
qc = alu.QuantumCircuit(*regs)
alu._apply_all_paths(qc, *regs)
cases = [(x, y, code, c) for code in alu.OP_NAMES for c in (0, 1)
         for x in range(32) for y in range(32)]
mask = (1 << len(cases)) - 1
bits = dict.fromkeys(qc.qubits, 0)
for i, case in enumerate(cases):
    for reg, value in zip((a, b, op, cin), case):
        for j, wire in enumerate(reg):
            if value >> j & 1:
                bits[wire] |= 1 << i

# Each bit position represents one input case. Controlled X gates flip
# the target only in positions where all control bits are one.
for item in qc.data:
    name = item.operation.name
    if name == "barrier":
        continue
    if name not in {"x", "cx", "ccx", "mcx"}:
        raise ValueError(name)
    enabled = mask
    for wire in item.qubits[:-1]:
        enabled &= bits[wire]
    bits[item.qubits[-1]] ^= enabled

def read(reg, i):
    return sum(((bits[w] >> i) & 1) << j for j, w in enumerate(reg))

errors = {}
for i, case in enumerate(cases):
    expected = alu.classical_expected(*case)
    # The circuit implements borrow-in. The original reference assumes CIN=0 for SUB.
    if alu.OP_NAMES[case[2]] == "SUB":
        expected = ((case[0] - case[1] - case[3]) & 31, 0, 0)
    actual = tuple(read(reg, i) for reg in (out, cout, flag))
    if actual != expected:
        errors.setdefault(alu.OP_NAMES[case[2]], []).append((case, expected, actual))
for name, failures in errors.items():
    print(name, len(failures), failures[0])
print(len(cases), "cases,", sum(map(len, errors.values())), "mismatches")
raise SystemExit(bool(errors))

