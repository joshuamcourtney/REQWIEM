#!/usr/bin/env python
# coding: utf-8

import numpy as np
# Import Qiskit components for quantum computing
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
# Import Aer simulator from Qiskit for running quantum circuits
from qiskit_aer import Aer  

from qiskit.circuit.library.standard_gates import CXGate
# - `CXGate`: CNOT (controlled-X) gate for entanglement.

from qiskit.circuit.library import XGate, CCXGate, CRXGate
# - `XGate`: Pauli-X gate (acts like a classical NOT gate).
# - `CCXGate`: Toffoli gate (controlled-controlled-X).

from qiskit.quantum_info import Statevector
# - `Statevector`: Represents quantum state vectors.

import re

def ccrx(circuit, theta, ctrl1, ctrl2, target):
    circuit.cx(ctrl2, target)
    circuit.append(CRXGate(theta/2), [ctrl1, target])
    circuit.cx(ctrl2, target)
    circuit.append(CRXGate(-theta/2), [ctrl1, target])
    circuit.cx(ctrl1, ctrl2)
    circuit.append(CRXGate(theta/2), [ctrl2, target])
    circuit.cx(ctrl1, ctrl2)
    circuit.append(CRXGate(-theta/2), [ctrl2, target])

def ccp(circuit, theta, ctrl1, ctrl2, target):
    circuit.cx(ctrl2, target)
    circuit.cp(theta/2, ctrl1, target)
    circuit.cx(ctrl2, target)
    circuit.cp(-theta/2, ctrl1, target)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(theta/2, ctrl2, target)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(-theta/2, ctrl2, target)

def cccp(circuit, theta, ctrl1, ctrl2, ctrl3, target, ancilla):
    # First part: Control on ctrl1 and ctrl2, target on ancilla
    circuit.cx(ctrl2, ancilla)
    circuit.cp(theta/2, ctrl1, ancilla)
    circuit.cx(ctrl2, ancilla)
    circuit.cp(-theta/2, ctrl1, ancilla)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(theta/2, ctrl2, ancilla)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(-theta/2, ctrl2, ancilla)
    
    # Second part: Control on ancilla and ctrl3, target on target
    circuit.cx(ctrl3, target)
    circuit.cp(theta/2, ancilla, target)
    circuit.cx(ctrl3, target)
    circuit.cp(-theta/2, ancilla, target)
    circuit.cx(ancilla, ctrl3)
    circuit.cp(theta/2, ctrl3, target)
    circuit.cx(ancilla, ctrl3)
    circuit.cp(-theta/2, ctrl3, target)
    
    # Uncompute the ancilla
    circuit.cx(ctrl2, ancilla)
    circuit.cp(theta/2, ctrl1, ancilla)
    circuit.cx(ctrl2, ancilla)
    circuit.cp(-theta/2, ctrl1, ancilla)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(theta/2, ctrl2, ancilla)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(-theta/2, ctrl2, ancilla)

def ccccp(circuit, theta, ctrl1, ctrl2, ctrl3, ctrl4, target, ancilla1, ancilla2):
    # First part: Control on ctrl1 and ctrl2, target on ancilla1
    circuit.cx(ctrl2, ancilla1)
    circuit.cp(theta/2, ctrl1, ancilla1)
    circuit.cx(ctrl2, ancilla1)
    circuit.cp(-theta/2, ctrl1, ancilla1)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(theta/2, ctrl2, ancilla1)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(-theta/2, ctrl2, ancilla1)
    
    # Second part: Control on ancilla1 and ctrl3, target on ancilla2
    circuit.cx(ctrl3, ancilla2)
    circuit.cp(theta/2, ancilla1, ancilla2)
    circuit.cx(ctrl3, ancilla2)
    circuit.cp(-theta/2, ancilla1, ancilla2)
    circuit.cx(ancilla1, ctrl3)
    circuit.cp(theta/2, ctrl3, ancilla2)
    circuit.cx(ancilla1, ctrl3)
    circuit.cp(-theta/2, ctrl3, ancilla2)
    
    # Third part: Control on ancilla2 and ctrl4, target on target
    circuit.cx(ctrl4, target)
    circuit.cp(theta/2, ancilla2, target)
    circuit.cx(ctrl4, target)
    circuit.cp(-theta/2, ancilla2, target)
    circuit.cx(ancilla2, ctrl4)
    circuit.cp(theta/2, ctrl4, target)
    circuit.cx(ancilla2, ctrl4)
    circuit.cp(-theta/2, ctrl4, target)
    
    # Uncompute ancilla2
    circuit.cx(ctrl3, ancilla2)
    circuit.cp(theta/2, ancilla1, ancilla2)
    circuit.cx(ctrl3, ancilla2)
    circuit.cp(-theta/2, ancilla1, ancilla2)
    circuit.cx(ancilla1, ctrl3)
    circuit.cp(theta/2, ctrl3, ancilla2)
    circuit.cx(ancilla1, ctrl3)
    circuit.cp(-theta/2, ctrl3, ancilla2)
    
    # Uncompute ancilla1
    circuit.cx(ctrl2, ancilla1)
    circuit.cp(theta/2, ctrl1, ancilla1)
    circuit.cx(ctrl2, ancilla1)
    circuit.cp(-theta/2, ctrl1, ancilla1)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(theta/2, ctrl2, ancilla1)
    circuit.cx(ctrl1, ctrl2)
    circuit.cp(-theta/2, ctrl2, ancilla1)

def ccrx_inverse(circuit, theta, ctrl1, ctrl2, target):
    """Constructs the inverse of a doubly-controlled RX (CCRX) gate."""
    circuit.append(CRXGate(theta/2), [ctrl2, target])
    circuit.cx(ctrl1, ctrl2)
    circuit.append(CRXGate(-theta/2), [ctrl2, target])
    circuit.cx(ctrl1, ctrl2)
    circuit.append(CRXGate(theta/2), [ctrl1, target])
    circuit.cx(ctrl2, target)
    circuit.append(CRXGate(-theta/2), [ctrl1, target])
    circuit.cx(ctrl2, target)

def cqft(qc, register, n_qubits):

    #I'm applying the swap first because bit order is backwards!
    for i in range(n_qubits // 2):
        qc.swap(register[i], register[n_qubits - 1 - i])
    
    # Then apply standard QFT
    for i in range(n_qubits):
        qc.h(register[i])
        for j in range(i + 1, n_qubits):
            angle = np.pi / (2 ** (j - i))
            qc.cp(angle, register[j], register[i])

    qc.x(register[n_qubits-1])  # Flip the highest bit to swap halves 

def ciqft(qc, register, n_qubits):

    # Flip the highest bit back
    qc.x(register[n_qubits-1])  # Flip highest bit again

    # First reverse qubit order (part of QFT^(-1))
    for i in reversed(range(n_qubits)):
        for j in reversed(range(i + 1, n_qubits)):
            angle = -np.pi / (2 ** (j - i))
            qc.cp(angle, register[j], register[i])
        qc.h(register[i])
    
    # Then reverse bits AFTER inverse QFT to flip bit order back
    for i in range(n_qubits // 2):
        qc.swap(register[i], register[n_qubits - 1 - i])

def cqft3d(qc, registers):
    register1 = registers[0]
    register2 = registers[1]
    register3 = registers[2]
    QUBITS1 = register1.size
    QUBITS2 = register2.size
    QUBITS3 = register3.size
    cqft(qc, register1, QUBITS1)
    cqft(qc, register2, QUBITS2)
    cqft(qc, register3, QUBITS3)


def cqft4d(qc, registers):
    register1 = registers[0]
    register2 = registers[1]
    register3 = registers[2]
    register4 = registers[3]
    QUBITS1 = register1.size
    QUBITS2 = register2.size
    QUBITS3 = register3.size
    QUBITS4 = register4.size
    cqft(qc, register1, QUBITS1)
    cqft(qc, register2, QUBITS2)
    cqft(qc, register3, QUBITS3)
    cqft(qc, register4, QUBITS4)

def ciqft3d(qc, registers):
    register1 = registers[0]
    register2 = registers[1]
    register3 = registers[2]
    QUBITS1 = register1.size
    QUBITS2 = register2.size
    QUBITS3 = register3.size
    ciqft(qc, register1, QUBITS1)
    ciqft(qc, register2, QUBITS2)
    ciqft(qc, register3, QUBITS3)

def ciqft4d(qc, registers):
    register1 = registers[0]
    register2 = registers[1]
    register3 = registers[2]
    register4 = registers[3]
    QUBITS1 = register1.size
    QUBITS2 = register2.size
    QUBITS3 = register3.size
    QUBITS4 = register4.size
    ciqft(qc, register1, QUBITS1)
    ciqft(qc, register2, QUBITS2)
    ciqft(qc, register3, QUBITS3)
    ciqft(qc, register4, QUBITS4)

def qft(qc, register, n_qubits):

    #I'm applying the swap first because bit order is backwards!
    for i in range(n_qubits // 2):
        qc.swap(register[i], register[n_qubits - 1 - i])
    
    # Then apply standard QFT
    for i in range(n_qubits):
        qc.h(register[i])
        for j in range(i + 1, n_qubits):
            angle = np.pi / (2 ** (j - i))
            qc.cp(angle, register[j], register[i])

def iqft(qc, register, n_qubits):

    # First reverse qubit order (part of QFT^(-1))
    for i in reversed(range(n_qubits)):
        for j in reversed(range(i + 1, n_qubits)):
            angle = -np.pi / (2 ** (j - i))
            qc.cp(angle, register[j], register[i])
        qc.h(register[i])
    
    # Then reverse bits AFTER inverse QFT to flip bit order back
    for i in range(n_qubits // 2):
        qc.swap(register[i], register[n_qubits - 1 - i])

def X(target):
    operations = [
        (XGate(), [target])
    ]
    return operations

def IF(ctrl, target):
    operations = [
        (CXGate(), [ctrl, target])
    ]
    return operations

def AND(ctrl1, ctrl2, target):
    operations = [
        (CCXGate(), [ctrl1, ctrl2, target])
    ]
    return operations

def invAND(ctrl1, ctrl2, target):
    operations = AND(ctrl1, ctrl2, target)
    return operations

def OR(ctrl1, ctrl2, target):
    operations = [
        (XGate(), [ctrl1]),
        (XGate(), [ctrl2]),
        (XGate(), [target]),
        (CCXGate(), [ctrl1, ctrl2, target]),
        (XGate(), [ctrl1]),
        (XGate(), [ctrl2])
    ]
    return operations

def invOR(ctrl1, ctrl2, target):
    operations = list(reversed(OR(ctrl1, ctrl2, target)))
    return operations