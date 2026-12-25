# 5-bit quantum ALU

A Qiskit circuit uses a 4-bit opcode to select one of 15 operations on two 5-bit operands. The 33 qubits include the inputs, opcode, carry input, output, carry output, equality flag, ten scratch qubits and a selector.

[Explore the circuit](quantum_alu.py) · [Check the truth table](verify.py)

## Reading the result

Aer reports seven classical bits in the order **FLAG | COUT | OUT[4:0]**. For example, adding 28 and 4 produces `0 1 00000`. The five output bits wrap to zero and the carry records the extra 32.

| Opcode | Operation |
| --- | --- |
| 0000 through 0010 | AND, OR, XOR |
| 0011 through 0101 | NAND, NOR, XNOR |
| 0110 | A + B + CIN |
| 0111 | A - B - CIN, modulo 32 |
| 1000, 1001 | Increment or decrement A |
| 1010, 1011 | Logical left or right shift by one |
| 1100, 1101 | Pass A or B |
| 1110 | Set FLAG when A equals B |

Opcode 1111 is unassigned. For ordinary subtraction set CIN to zero. The original classical_expected function assumes this setting for SUB. With CIN set to one the circuit subtracts an additional unit. The separate verifier explicitly models that borrow input.

## Run locally

Tested with Python 3.14. Use a virtual environment and run these commands in the repository directory.

```sh
python -m pip install -r requirements.txt
python -X utf8 -c "import quantum_alu as alu; alu.run_simulation_tests()"
python verify.py
```

To run the built-in tests and generate circuit diagrams, use `python -X utf8 quantum_alu.py`.

## Verification

- **Qiskit Aer** passed all 15 built-in examples using the matrix product state simulator.
- **Basis-state check** matched all 30,720 combinations of 32 values per operand, 15 opcodes and two carry inputs under the borrow convention above. The verifier evaluates the controlled-X gate list using packed integers and checks OUT, COUT and FLAG.

These checks cover classical outputs on basis inputs. They do not establish phase behavior, scratch-register cleanup or performance on quantum hardware.
