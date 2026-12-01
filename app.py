import json
import math

import numpy as np
import streamlit as st
import streamlit.components.v1 as components


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Two-DOF Mass-Spring Simulator",
    page_icon="⚙️",
    layout="wide",
)

st.title("Two-DOF Mass-Spring System Solver")
st.caption(
    "Undamped Free Vibration | Forward Analysis | Inverse Analysis "
    "| Interactive Manual Configuration"
)


# ============================================================
# 2. NUMERICAL SOLVER
# ============================================================

def solve_system(m1, m2, k1, k2):
    """Solve the symmetric generalized eigenvalue problem K phi = w² M phi."""
    values = (m1, m2, k1, k2)
    if not all(np.isfinite(values)) or min(values) <= 0:
        raise ValueError("Massa dan konstanta pegas harus positif dan berhingga.")

    mass_matrix = np.diag([m1, m2]).astype(float)
    stiffness_matrix = np.array(
        [[k1 + k2, -k2], [-k2, k2]],
        dtype=float,
    )

    inv_sqrt_mass = np.diag([1.0 / math.sqrt(m1), 1.0 / math.sqrt(m2)])
    normalized = inv_sqrt_mass @ stiffness_matrix @ inv_sqrt_mass

    eigenvalues, eigenvectors_normalized = np.linalg.eigh(normalized)

    if np.any(eigenvalues <= 0):
        raise ValueError("Sistem tidak menghasilkan eigenvalue positif.")

    omega = np.sqrt(eigenvalues)
    frequency = omega / (2.0 * math.pi)

    # Convert eigenvectors to physical displacement coordinates.
    modes = inv_sqrt_mass @ eigenvectors_normalized

    # Normalize each mode so its first component is exactly +1.
    for index in range(2):
        modes[:, index] /= modes[0, index]

    return {
        "M": mass_matrix,
        "K": stiffness_matrix,
        "eigenvalues": eigenvalues,
        "omega": omega,
        "frequency": frequency,
        "modes": modes,
    }


def inverse_springs_from_masses(m1, m2, f1, f2):
    """Find all positive (k1, k2) pairs matching two natural frequencies."""
    if min(m1, m2, f1, f2) <= 0 or f1 >= f2:
        return []

    lam1, lam2 = (2.0 * math.pi * f1) ** 2, (2.0 * math.pi * f2) ** 2
    product = m1 * m2 * lam1 * lam2
    coefficient = m2 * (lam1 + lam2)

    # (m1+m2) k2² - coefficient*k2 + product = 0
    roots = np.roots([m1 + m2, -coefficient, product])
    solutions = []

    for root in roots:
        if abs(float(np.imag(root))) > 1e-8:
            continue
        k2 = float(np.real(root))
        if k2 <= 0:
            continue
        k1 = product / k2
        check = solve_system(m1, m2, k1, k2)
        error = float(np.max(np.abs(check["frequency"] - [f1, f2])))
        if error < 1e-6:
            solutions.append({"k1": k1, "k2": k2, "error": error})

    # Remove numerical duplicates in the repeated-root case.
    unique = []
