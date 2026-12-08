#!/usr/bin/env python3
"""Gate of one perturbed bond for --perturb-ptm=FILE of the strip programs.

  python3 scripts/make_perturb_ptm.py XY_ANGLE ZZ_ANGLE out.txt

Writes the 256 numbers of the PTM of  exp[-i(XY_ANGLE/2)(XX+YY)] · exp[-i(ZZ_ANGLE/2) ZZ]
in the layout of the generated tables. The nominal bond (J=1, epsilon=0.1) is 0.1 1.0;
the gate of --perturb-bond=B,0.8 is 0.08 0.0 (no ZZ rotation).
"""
import sys
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, "scripts")
import build_ptm as B

I, X, Y, Z = B.PAULIS
a, d, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
U = expm(-1j * a / 2 * (np.kron(X, X) + np.kron(Y, Y))) @ expm(-1j * d / 2 * np.kron(Z, Z))
np.savetxt(out, B.two_qubit_ptm(U).reshape(-1), fmt="%.9e")
