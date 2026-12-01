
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
    "| Interactive Mechanical Simulation"
)


# ============================================================
# 2. NUMERICAL SOLVER
# ============================================================

def solve_system(m1, m2, k1, k2):
    """Solve K phi = omega^2 M phi."""

    values = np.asarray([m1, m2, k1, k2], dtype=float)

    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(
            "Massa dan konstanta pegas harus positif dan berhingga."
        )

    M = np.diag([m1, m2]).astype(float)

    K = np.array(
        [
            [k1 + k2, -k2],
            [-k2, k2],
        ],
        dtype=float,
    )

    inv_sqrt_M = np.diag(
        [1.0 / math.sqrt(m1), 1.0 / math.sqrt(m2)]
    )

    A = inv_sqrt_M @ K @ inv_sqrt_M

    eigenvalues, eigenvectors = np.linalg.eigh(A)

    if np.any(eigenvalues <= 0):
        raise ValueError("Eigenvalue sistem harus positif.")

    omega = np.sqrt(eigenvalues)
    frequency = omega / (2.0 * math.pi)

    # Transform eigenvectors to physical coordinates.
    modes = inv_sqrt_M @ eigenvectors

    # Normalize each mode so that its first component is +1.
    for i in range(2):
        if abs(modes[0, i]) < 1e-12:
            raise ValueError("Bentuk modus tidak dapat dinormalisasi.")

        modes[:, i] /= modes[0, i]

    return {
        "M": M,
        "K": K,
        "eigenvalues": eigenvalues,
        "omega": omega,
        "frequency": frequency,
        "modes": modes,
    }


# ============================================================
# 3. INVERSE ANALYSIS: FIND SPRING CONSTANTS
# ============================================================

def inverse_springs_from_masses(m1, m2, f1, f2):
    """Find positive k1 and k2 matching two natural frequencies."""

    values = np.asarray([m1, m2, f1, f2], dtype=float)

    if (
        not np.all(np.isfinite(values))
        or np.any(values <= 0)
        or f1 >= f2
    ):
        return []

    lam1 = (2.0 * math.pi * f1) ** 2
    lam2 = (2.0 * math.pi * f2) ** 2

    product = m1 * m2 * lam1 * lam2

    # (m1 + m2) k2^2
    # - m1*m2*(lam1+lam2) k2
    # + m2*product = 0

    a = m1 + m2
    b = -m1 * m2 * (lam1 + lam2)
    c = m2 * product

    discriminant = b * b - 4.0 * a * c

    tolerance = 1e-12 * max(
        b * b,
        abs(4.0 * a * c),
        1.0,
    )

    if discriminant < -tolerance:
        return []

    discriminant = max(0.0, discriminant)
    sqrt_disc = math.sqrt(discriminant)

    # Numerically stable quadratic formula.
    q = -0.5 * (
        b + math.copysign(sqrt_disc, b)
    )

    if abs(q) < 1e-15:
        roots = [-b / (2.0 * a)]
    else:
        roots = [q / a, c / q]

    solutions = []

    for root in roots:

        k2 = float(root)

        if not np.isfinite(k2) or k2 <= 0:
            continue

        k1 = product / k2

        if not np.isfinite(k1) or k1 <= 0:
            continue

        try:
            check = solve_system(m1, m2, k1, k2)
        except (ValueError, np.linalg.LinAlgError):
            continue

        target = np.array([f1, f2], dtype=float)
        calculated = check["frequency"]

        if np.allclose(
            calculated,
            target,
            rtol=1e-7,
            atol=1e-9,
        ):
            solutions.append({
                "k1": float(k1),
                "k2": float(k2),
                "error": float(np.max(np.abs(calculated - target))),
            })

    unique = []

    for item in sorted(solutions, key=lambda x: x["k2"]):

        duplicate = any(
            np.isclose(
                item["k2"],
                existing["k2"],
                rtol=1e-7,
                atol=1e-10,
            )
            for existing in unique
        )

        if not duplicate:
            unique.append(item)

    return unique


# ============================================================
# 4. INVERSE ANALYSIS: FIND MASSES
# ============================================================

def inverse_masses_from_springs(k1, k2, f1, f2):
    """Find positive m1 and m2 matching two natural frequencies."""

    values = np.asarray([k1, k2, f1, f2], dtype=float)

    if (
        not np.all(np.isfinite(values))
        or np.any(values <= 0)
        or f1 >= f2
    ):
        return []

    lam1 = (2.0 * math.pi * f1) ** 2
    lam2 = (2.0 * math.pi * f2) ** 2

    product = k1 * k2 / (lam1 * lam2)

    # (k1+k2)m2^2
    # - product*(lam1+lam2)m2
    # + product*k2 = 0

    a = k1 + k2
    b = -product * (lam1 + lam2)
    c = product * k2

    discriminant = b * b - 4.0 * a * c

    tolerance = 1e-12 * max(
        b * b,
        abs(4.0 * a * c),
        1.0,
    )

    if discriminant < -tolerance:
        return []

    discriminant = max(0.0, discriminant)
    sqrt_disc = math.sqrt(discriminant)

    q = -0.5 * (
        b + math.copysign(sqrt_disc, b)
    )

    if abs(q) < 1e-15:
        roots = [-b / (2.0 * a)]
    else:
        roots = [q / a, c / q]

    solutions = []

    for root in roots:

        m2 = float(root)

        if not np.isfinite(m2) or m2 <= 0:
            continue

        m1 = product / m2

        if not np.isfinite(m1) or m1 <= 0:
            continue

        try:
            check = solve_system(m1, m2, k1, k2)
        except (ValueError, np.linalg.LinAlgError):
            continue

        target = np.array([f1, f2], dtype=float)
        calculated = check["frequency"]

        if np.allclose(
            calculated,
            target,
            rtol=1e-7,
            atol=1e-9,
        ):
            solutions.append({
                "m1": float(m1),
                "m2": float(m2),
                "error": float(np.max(np.abs(calculated - target))),
            })

    unique = []

    for item in sorted(solutions, key=lambda x: x["m2"]):

        duplicate = any(
            np.isclose(
                item["m2"],
                existing["m2"],
                rtol=1e-7,
                atol=1e-10,
            )
            for existing in unique
        )

        if not duplicate:
            unique.append(item)

    return unique


# ============================================================
# 5. MODAL COEFFICIENTS
# ============================================================

def modal_coefficients(result, u0, v0):
    """
    u(t) = Phi [C cos(omega*t) + D sin(omega*t)]

    C = Phi^(-1) u0
    D = diag(omega)^(-1) Phi^(-1) v0
    """

    phi = result["modes"]
    omega = result["omega"]

    C = np.linalg.solve(
        phi,
        np.asarray(u0, dtype=float),
    )

    D = np.linalg.solve(
        phi,
        np.asarray(v0, dtype=float),
    ) / omega

    return C, D


def format_vector(values, digits=6):
    return ", ".join(
        f"{float(x):.{digits}g}"
        for x in values
    )


# ============================================================
# 6. SIDEBAR: ANALYSIS PARAMETERS
# ============================================================

st.sidebar.title("Simulation Parameters")

analysis = st.sidebar.radio(
    "Analysis Mode",
    [
        "Forward Analysis",
        "Inverse Analysis",
    ],
)

inverse_type = None
solutions = []

if analysis == "Forward Analysis":

    st.sidebar.subheader("Mass Parameters")

    m1 = st.sidebar.number_input(
        "Mass m1 (kg)",
        min_value=0.001,
        value=1.0,
        step=0.1,
    )

    m2 = st.sidebar.number_input(
        "Mass m2 (kg)",
        min_value=0.001,
        value=1.0,
        step=0.1,
    )

    st.sidebar.subheader("Spring Parameters")

    k1 = st.sidebar.number_input(
        "Spring Constant k1 (N/m)",
        min_value=0.001,
        value=100.0,
        step=10.0,
    )

    k2 = st.sidebar.number_input(
        "Spring Constant k2 (N/m)",
        min_value=0.001,
        value=100.0,
        step=10.0,
    )

else:

    st.sidebar.subheader("Inverse Problem")

    inverse_type = st.sidebar.radio(
        "What should be calculated?",
        [
            "Find spring constants",
            "Find masses",
        ],
    )

    f1_input = st.sidebar.number_input(
        "Target frequency f1 (Hz)",
        min_value=0.001,
        value=0.9836,
        step=0.05,
        format="%.5f",
    )

    f2_input = st.sidebar.number_input(
        "Target frequency f2 (Hz)",
        min_value=0.002,
        value=2.5752,
        step=0.05,
        format="%.5f",
    )

    if inverse_type == "Find spring constants":

        st.sidebar.subheader("Known Masses")

        m1 = st.sidebar.number_input(
            "Known mass m1 (kg)",
            min_value=0.001,
            value=1.0,
            step=0.1,
        )

        m2 = st.sidebar.number_input(
            "Known mass m2 (kg)",
            min_value=0.001,
            value=1.0,
            step=0.1,
        )

        solutions = inverse_springs_from_masses(
            m1, m2, f1_input, f2_input
        )

        if not solutions:
            st.error(
                "Tidak ditemukan pasangan konstanta pegas positif "
                "yang memenuhi kedua frekuensi."
            )
            st.stop()

        selected_solution = st.sidebar.selectbox(
            "Select solution",
            range(len(solutions)),
            format_func=lambda i: (
                f"Solution {i + 1}: "
                f"k1={solutions[i]['k1']:.5g}, "
                f"k2={solutions[i]['k2']:.5g} N/m"
            ),
        )

        k1 = solutions[selected_solution]["k1"]
        k2 = solutions[selected_solution]["k2"]

    else:

        st.sidebar.subheader("Known Spring Constants")

        k1 = st.sidebar.number_input(
            "Known spring constant k1 (N/m)",
            min_value=0.001,
            value=100.0,
            step=10.0,
        )

        k2 = st.sidebar.number_input(
            "Known spring constant k2 (N/m)",
            min_value=0.001,
            value=100.0,
            step=10.0,
        )

        solutions = inverse_masses_from_springs(
            k1, k2, f1_input, f2_input
        )

        if not solutions:
            st.error(
                "Tidak ditemukan pasangan massa positif "
                "yang memenuhi kedua frekuensi."
            )
            st.stop()

        selected_solution = st.sidebar.selectbox(
            "Select solution",
            range(len(solutions)),
            format_func=lambda i: (
                f"Solution {i + 1}: "
                f"m1={solutions[i]['m1']:.5g}, "
                f"m2={solutions[i]['m2']:.5g} kg"
            ),
        )

        m1 = solutions[selected_solution]["m1"]
        m2 = solutions[selected_solution]["m2"]


# ============================================================
# 7. INITIAL CONDITIONS
# ============================================================

st.sidebar.divider()
st.sidebar.subheader("Initial Conditions")

u10 = st.sidebar.number_input(
    "Initial displacement u1 (m)",
    value=0.05,
    step=0.01,
    format="%.4f",
)

u20 = st.sidebar.number_input(
    "Initial displacement u2 (m)",
    value=0.0,
    step=0.01,
    format="%.4f",
)

v10 = st.sidebar.number_input(
    "Initial velocity v1 (m/s)",
    value=0.0,
    step=0.01,
    format="%.4f",
)

v20 = st.sidebar.number_input(
    "Initial velocity v2 (m/s)",
    value=0.0,
    step=0.01,
    format="%.4f",
)


# ============================================================
# 8. MANUAL CONFIGURATION
# ============================================================

st.sidebar.divider()
st.sidebar.subheader("Manual Configuration / Inverse")

st.sidebar.caption(
    "Massa dapat digeser pada gambar. Percepatan sesaat "
    "digunakan untuk estimasi massa berdasarkan persamaan gerak."
)

manual_a1 = st.sidebar.number_input(
    "Acceleration a1 (m/s²)",
    value=-5.0,
    step=0.5,
    format="%.4f",
)

manual_a2 = st.sidebar.number_input(
    "Acceleration a2 (m/s²)",
    value=5.0,
    step=0.5,
    format="%.4f",
)


# ============================================================
# 9. SOLVE SYSTEM
# ============================================================

try:
    result = solve_system(m1, m2, k1, k2)

except ValueError as exc:
    st.error(str(exc))
    st.stop()


omega = result["omega"]
frequency = result["frequency"]
modes = result["modes"]

C, D = modal_coefficients(
    result,
    [u10, u20],
    [v10, v20],
)


# ============================================================
# 10. NUMERICAL RESULTS
# ============================================================

st.divider()
st.header("1. Numerical Results")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Natural frequency f₁", f"{frequency[0]:.6f} Hz")
c2.metric("Natural frequency f₂", f"{frequency[1]:.6f} Hz")
c3.metric("Angular frequency ω₁", f"{omega[0]:.6f} rad/s")
c4.metric("Angular frequency ω₂", f"{omega[1]:.6f} rad/s")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Mass m₁", f"{m1:.6g} kg")
c2.metric("Mass m₂", f"{m2:.6g} kg")
c3.metric("Spring k₁", f"{k1:.6g} N/m")
c4.metric("Spring k₂", f"{k2:.6g} N/m")


if analysis == "Inverse Analysis":

    st.success(
        "Parameter inverse berhasil divalidasi menggunakan forward solver. "
        f"Frekuensi hasil validasi: {frequency[0]:.6f} Hz dan "
        f"{frequency[1]:.6f} Hz."
    )

    st.subheader("Inverse Solution Details")

    for index, solution in enumerate(solutions):

        if inverse_type == "Find spring constants":
            description = (
                f"k₁ = {solution['k1']:.8g} N/m, "
                f"k₂ = {solution['k2']:.8g} N/m"
            )
        else:
            description = (
                f"m₁ = {solution['m1']:.8g} kg, "
                f"m₂ = {solution['m2']:.8g} kg"
            )

        st.write(f"**Solution {index + 1}:** {description}")

        st.caption(
            f"Maximum frequency error: {solution['error']:.3e} Hz"
        )


# ============================================================
# 11. MODE SHAPES
# ============================================================

st.subheader("2. Mode Shapes")

col1, col2 = st.columns(2)

col1.write(f"**Mode 1:** `[1, {modes[1, 0]:.7g}]`")
col2.write(f"**Mode 2:** `[1, {modes[1, 1]:.7g}]`")


# ============================================================
# 12. MATHEMATICAL MODEL
# ============================================================

st.subheader("3. Mathematical Model")

st.latex(r"M\ddot{\mathbf{u}}+K\mathbf{u}=\mathbf{0}")

st.latex(
    rf"M=\begin{{bmatrix}}{m1:.6g}&0\\0&{m2:.6g}\end{{bmatrix}},"
    rf"\qquad "
    rf"K=\begin{{bmatrix}}{k1+k2:.6g}&{-k2:.6g}\\"
    rf"{-k2:.6g}&{k2:.6g}\end{{bmatrix}}"
)

st.latex(r"\det(K-\omega^2M)=0")


# ============================================================
# 13. GENERAL SOLUTION
# ============================================================

st.subheader("4. General Solution")

st.caption(
    "Solusi berikut dihitung dari kondisi awal pada sidebar."
)

st.latex(
    r"\mathbf{u}(t)=\sum_{i=1}^{2}\boldsymbol{\phi}_i"
    r"\left[C_i\cos(\omega_i t)+D_i\sin(\omega_i t)\right]"
)

st.write(f"Koefisien C: `[{format_vector(C)}]`")
st.write(f"Koefisien D: `[{format_vector(D)}]`")

phi1 = modes[:, 0]
phi2 = modes[:, 1]

st.latex(
    rf"\boldsymbol{{\phi}}_1="
    rf"\begin{{bmatrix}}1\\{phi1[1]:.7g}\end{{bmatrix}},"
    rf"\quad "
    rf"\boldsymbol{{\phi}}_2="
    rf"\begin{{bmatrix}}1\\{phi2[1]:.7g}\end{{bmatrix}}"
)

st.latex(
    rf"u_1(t)={C[0]:.6g}\cos({omega[0]:.6g}t)"
    rf"+{D[0]:.6g}\sin({omega[0]:.6g}t)"
    rf"+{C[1]:.6g}\cos({omega[1]:.6g}t)"
    rf"+{D[1]:.6g}\sin({omega[1]:.6g}t)"
)

st.latex(
    rf"u_2(t)={phi1[1]*C[0]:.6g}\cos({omega[0]:.6g}t)"
    rf"+{phi1[1]*D[0]:.6g}\sin({omega[0]:.6g}t)"
    rf"+{phi2[1]*C[1]:.6g}\cos({omega[1]:.6g}t)"
    rf"+{phi2[1]*D[1]:.6g}\sin({omega[1]:.6g}t)"
)


# ============================================================
# 14. DATA FOR JAVASCRIPT
# ============================================================

simulation_data = {
    "m1": float(m1),
    "m2": float(m2),
    "k1": float(k1),
    "k2": float(k2),

    "u10": float(u10),
    "u20": float(u20),

    "v10": float(v10),
    "v20": float(v20),

    "w1": float(omega[0]),
    "w2": float(omega[1]),

    "phi11": float(modes[0, 0]),
    "phi21": float(modes[1, 0]),

    "phi12": float(modes[0, 1]),
    "phi22": float(modes[1, 1]),

    "a1": float(manual_a1),
    "a2": float(manual_a2),
}

params_json = json.dumps(
    simulation_data,
    allow_nan=False,
)


# ============================================================
# 15. HTML AND JAVASCRIPT
# ============================================================

html_code = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 10px;
    font-family: Arial, sans-serif;
    color: #263445;
    background: transparent;
}

.panel {
    background: white;
    border: 1px solid #dce3eb;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 13px;
}

h3 {
    margin: 0 0 12px;
    font-size: 17px;
}

.controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}

button, select, input {
    border: 1px solid #ccd5df;
    border-radius: 7px;
    padding: 9px 12px;
    font: inherit;
}

button {
    border: 0;
    background: #2877b9;
    color: white;
    font-weight: 600;
    cursor: pointer;
}

button.secondary {
    background: #e8edf3;
    color: #263445;
}

button:disabled {
    opacity: .45;
    cursor: not-allowed;
}

.status {
    margin-left: auto;
    font-size: 12px;
    color: #66788a;
}

.readings {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 9px;
    margin-top: 13px;
}

.reading {
    background: #f2f6fa;
    border-radius: 8px;
    padding: 10px;
    min-width: 0;
}

.reading small {
    display: block;
    color: #66788a;
    margin-bottom: 5px;
}

.reading strong {
    font-size: 17px;
    overflow-wrap: anywhere;
}

canvas {
    width: 100%;
    display: block;
}

#system {
    height: 480px;
    touch-action: none;
    cursor: grab;
}

#system.dragging {
    cursor: grabbing;
}

#graph {
    height: 300px;
}

.legend {
    display: flex;
    gap: 16px;
    font-size: 12px;
    color: #66788a;
    margin-top: 7px;
    flex-wrap: wrap;
}

.dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 5px;
}

.note {
    font-size: 12px;
    color: #66788a;
    line-height: 1.5;
}

.parameter-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 12px;
}

.parameter {
    background: #f2f6fa;
    padding: 9px;
    border-radius: 8px;
    min-width: 0;
}

.parameter small {
    display: block;
    color: #66788a;
    margin-bottom: 4px;
}

.parameter strong {
    font-size: 13px;
    overflow-wrap: anywhere;
}

.inverse-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
}

.inverse-result {
    background: #f2f6fa;
    border-radius: 8px;
    padding: 12px;
    line-height: 1.6;
    overflow-wrap: anywhere;
}

@media(max-width:520px) {
    .readings {
        grid-template-columns: 1fr 1fr;
    }

    .parameter-grid {
        grid-template-columns: 1fr 1fr;
    }

    .status {
        width: 100%;
        margin: 0;
    }

    .inverse-grid {
        grid-template-columns: 1fr;
    }
}
</style>
</head>

<body>

<div id="jsError"
style="display:none;background:#fff1f0;border:1px solid #d93025;
color:#8b1e18;padding:12px;border-radius:8px;margin-bottom:12px;
font:13px Arial,sans-serif;white-space:pre-wrap;">
</div>

<script>
window.addEventListener("error", function(event) {
    const box = document.getElementById("jsError");
    if (box) {
        box.style.display = "block";
        box.textContent = "JavaScript error: " +
            (event.message || "Unknown error") +
            (event.lineno ? "\nLine: " + event.lineno : "");
    }
});
</script>


<!-- SIMULATION CONTROL -->

<div class="panel">

    <h3>Simulation Control</h3>

    <div class="controls">

        <button id="play">▶ Play</button>
        <button id="pause" class="secondary">❚❚ Pause</button>
        <button id="reset" class="secondary">↺ Reset</button>

        <select id="mode">
            <option value="combined">Combined modes</option>
            <option value="1">Mode 1 only</option>
            <option value="2">Mode 2 only</option>
        </select>

        <select id="speed">
            <option value="0.25">0.25×</option>
            <option value="0.5">0.5×</option>
            <option value="1" selected>1×</option>
            <option value="1.5">1.5×</option>
            <option value="2">2×</option>
            <option value="3">3×</option>
        </select>

        <span class="status" id="status">● Initializing</span>

    </div>

    <div class="readings">

        <div class="reading">
            <small>Simulation time</small>
            <strong id="clock">0.000 s</strong>
        </div>

        <div class="reading">
            <small>Displacement u₁</small>
            <strong id="u1">0.00000 m</strong>
        </div>

        <div class="reading">
            <small>Displacement u₂</small>
            <strong id="u2">0.00000 m</strong>
        </div>

    </div>

    <div class="parameter-grid">

        <div class="parameter">
            <small>m₁</small>
            <strong id="readM1"></strong>
        </div>

        <div class="parameter">
            <small>m₂</small>
            <strong id="readM2"></strong>
        </div>

        <div class="parameter">
            <small>k₁</small>
            <strong id="readK1"></strong>
        </div>

        <div class="parameter">
            <small>k₂</small>
            <strong id="readK2"></strong>
        </div>

    </div>

    <p class="note">
        Posisi kesetimbangan ditampilkan terlebih dahulu. Setelah
        transisi kondisi awal selesai, tekan Play. Gerakan setelah
        Play mengikuti solusi modal secara langsung.
    </p>

</div>


<!-- MECHANICAL SYSTEM -->

<div class="panel">

    <h3>Live Mechanical System</h3>

    <div class="controls" style="margin-bottom:8px">

        <label class="note">
            Visual scale

            <select id="visualZoom">
                <option value="50">1 m = 50 px</option>
                <option value="100">1 m = 100 px</option>
                <option value="200" selected>1 m = 200 px</option>
                <option value="400">1 m = 400 px</option>
                <option value="800">1 m = 800 px</option>
            </select>
        </label>

        <span class="note">
            Zoom hanya mengubah tampilan, bukan nilai fisik.
        </span>

    </div>

    <canvas id="system"></canvas>

    <div class="legend">
        <span><i class="dot" style="background:#2877b9"></i>Mass 1</span>
        <span><i class="dot" style="background:#e69b32"></i>Mass 2</span>
        <span>Garis putus-putus = posisi kesetimbangan</span>
    </div>

    <p class="note">
        Seret massa ketika Ready atau Paused untuk mengubah simpangan.
        Posisi massa dihitung menggunakan u₁ dan u₂. Ukuran blok massa
        dan ketebalan garis pegas merupakan representasi visual parameter,
        bukan ukuran geometris fisik benda sebenarnya.
    </p>

</div>


<!-- DISPLACEMENT GRAPH -->

<div class="panel">

    <h3>Live Displacement Response</h3>

    <div class="controls" style="margin-bottom:8px">

        <label class="note">
            Time window

            <select id="timeWindow">
                <option value="auto" selected>Auto (2 slow periods)</option>
                <option value="0.5">0.5 s</option>
                <option value="1">1 s</option>
                <option value="2">2 s</option>
                <option value="4">4 s</option>
                <option value="8">8 s</option>
                <option value="16">16 s</option>
            </select>
        </label>

        <label class="note">
            Vertical range

            <select id="verticalRange">
                <option value="auto">Auto fit</option>
                <option value="0.02">±0.02 m</option>
                <option value="0.05">±0.05 m</option>
                <option value="0.1" selected>±0.10 m</option>
                <option value="0.25">±0.25 m</option>
                <option value="0.5">±0.50 m</option>
                <option value="1">±1.00 m</option>
            </select>
        </label>

    </div>

    <canvas id="graph"></canvas>

    <div class="legend">
        <span><i class="dot" style="background:#2877b9"></i>u₁(t)</span>
        <span><i class="dot" style="background:#e69b32"></i>u₂(t)</span>
        <span>Garis vertikal = waktu simulasi</span>
    </div>

</div>


<!-- INVERSE MASS ESTIMATION -->

<div class="panel">

    <h3>Manual Configuration - Inverse Mass Estimation</h3>

    <div class="inverse-grid">

        <label class="note">
            Acceleration a₁ (m/s²)
            <br>
            <input id="a1" type="number" step="0.01" value="__A1__">
        </label>

        <label class="note">
            Acceleration a₂ (m/s²)
            <br>
            <input id="a2" type="number" step="0.01" value="__A2__">
        </label>

    </div>

    <p class="note">
        Estimasi massa menggunakan persamaan M ü + K u = 0.
        Posisi dan percepatan harus berasal dari konfigurasi dinamis
        yang sama.
    </p>

    <div class="inverse-result" id="inverseResult">
        Geser massa untuk mengatur konfigurasi.
    </div>

</div>


<script>

const P = __PARAMS__;

const canvas = document.getElementById("system");
const graph = document.getElementById("graph");

const ctx = canvas.getContext("2d");
const gctx = graph.getContext("2d");

const W1 = P.w1;
const W2 = P.w2;

const PHI = [
    [P.phi11, P.phi12],
    [P.phi21, P.phi22]
];

const EQ = [145, 365];

const BASE_WIDTH = 94;
const BASE_HEIGHT = 38;

let mode = "combined";

let playing = false;
let simTime = 0;
let speed = 1;
let lastFrame = null;

let state = "initializing";

let prepStart = null;
const prepDuration = 700;

let equilibriumStart = null;
const equilibriumHold = 500;

let u0 = [P.u10, P.u20];
let v0 = [P.v10, P.v20];

let current = [0, 0];

let dragIndex = -1;

let visualScale = 200;

let coeff = makeCoefficients(u0, v0);


// ======================================================
// PARAMETER READOUT
// ======================================================

document.getElementById("readM1").textContent =
    P.m1.toPrecision(5) + " kg";

document.getElementById("readM2").textContent =
    P.m2.toPrecision(5) + " kg";

document.getElementById("readK1").textContent =
    P.k1.toPrecision(5) + " N/m";

document.getElementById("readK2").textContent =
    P.k2.toPrecision(5) + " N/m";


// ======================================================
// MASS DIMENSIONS
// ======================================================

function massDimensions(index) {

    const mass = index === 0 ? P.m1 : P.m2;

    // The reference mass is 1 kg.
    // This makes changes in absolute mass visible.
    const factor = Math.max(
        0.55,
        Math.min(1.8, Math.sqrt(mass))
    );

    return {
        w: BASE_WIDTH * factor,
        h: BASE_HEIGHT * factor
    };
}


// ======================================================
// SPRING VISUAL PROPERTIES
// ======================================================

function springProperties(k) {

    const stiffnessLevel = Math.log10(1 + k);

    return {
        width: Math.max(
            2,
            Math.min(5, 1.5 + stiffnessLevel * 0.65)
        ),
        amplitude: 7,
        coils: Math.max(
            7,
            Math.min(14, Math.round(7 + stiffnessLevel))
        )
    };
}


// ======================================================
// MODAL COEFFICIENTS
// ======================================================

function makeCoefficients(u, v) {

    const det =
        PHI[0][0] * PHI[1][1]
        - PHI[0][1] * PHI[1][0];

    if (Math.abs(det) < 1e-12) {
        throw new Error("Matriks mode singular.");
    }

    const C = [
        (
            u[0] * PHI[1][1]
            - u[1] * PHI[0][1]
        ) / det,

        (
            PHI[0][0] * u[1]
            - PHI[1][0] * u[0]
        ) / det
    ];

    const projectedVelocity = [
        (
            v[0] * PHI[1][1]
            - v[1] * PHI[0][1]
        ) / det,

        (
            PHI[0][0] * v[1]
            - PHI[1][0] * v[0]
        ) / det
    ];

    const D = [
        projectedVelocity[0] / W1,
        projectedVelocity[1] / W2
    ];

    return {C, D};
}


// ======================================================
// RESPONSE FUNCTION
// ======================================================

function response(t) {

    const q1 =
        coeff.C[0] * Math.cos(W1 * t)
        + coeff.D[0] * Math.sin(W1 * t);

    const q2 =
        coeff.C[1] * Math.cos(W2 * t)
        + coeff.D[1] * Math.sin(W2 * t);

    let first = 0;
    let second = 0;

    if (mode === "combined") {

        first =
            PHI[0][0] * q1
            + PHI[0][1] * q2;

        second =
            PHI[1][0] * q1
            + PHI[1][1] * q2;

    } else if (mode === "1") {

        first = PHI[0][0] * q1;
        second = PHI[1][0] * q1;

    } else {

        first = PHI[0][1] * q2;
        second = PHI[1][1] * q2;

    }

    return [first, second];
}


// ======================================================
// DISPLACEMENT ENVELOPE
// ======================================================

function displacementEnvelope() {

    const result = [0, 0];

    const activeModes =
        mode === "1" ? [0] :
        mode === "2" ? [1] :
        [0, 1];

    for (let j = 0; j < 2; j++) {

        for (const i of activeModes) {

            const amplitude = Math.hypot(
                coeff.C[i],
                coeff.D[i]
            );

            result[j] +=
                Math.abs(PHI[j][i]) * amplitude;
        }
    }

    return result;
}


// ======================================================
// CANVAS RESIZE
// ======================================================

function resizeCanvas(c, context) {

    const rect = c.getBoundingClientRect();

    const dpr = window.devicePixelRatio || 1;

    const targetWidth = Math.max(
        1,
        Math.round(rect.width * dpr)
    );

    const targetHeight = Math.max(
        1,
        Math.round(rect.height * dpr)
    );

    if (
        c.width !== targetWidth
        || c.height !== targetHeight
    ) {
        c.width = targetWidth;
        c.height = targetHeight;
    }

    context.setTransform(
        dpr,
        0,
        0,
        dpr,
        0,
        0
    );

    return {
        w: rect.width,
        h: rect.height
    };
}


// ======================================================
// DRAW SPRING
// ======================================================

function drawSpring(
    x,
    startY,
    endY,
    amplitude,
    coils,
    lineWidth,
    color
) {

    const length = endY - startY;

    ctx.beginPath();
    ctx.moveTo(x, startY);

    for (let i = 1; i <= coils * 2; i++) {

        const fraction = i / (coils * 2 + 1);

        const y = startY + length * fraction;

        const offset =
            i % 2 === 1
                ? amplitude
                : -amplitude;

        ctx.lineTo(x + offset, y);
    }

    ctx.lineTo(x, endY);

    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = "round";
    ctx.stroke();
}


// ======================================================
// DRAW MECHANICAL SYSTEM
// ======================================================

function drawSystem(u) {

    const {w, h} = resizeCanvas(canvas, ctx);

    ctx.clearRect(0, 0, w, h);

    const x = w / 2;

    // Positive displacement is upward.
    const y1 = EQ[0] - u[0] * visualScale;
    const y2 = EQ[1] - u[1] * visualScale;

    const d1 = massDimensions(0);
    const d2 = massDimensions(1);

    const topEnd = y1 - d1.h / 2;
    const middleStart = y1 + d1.h / 2;
    const middleEnd = y2 - d2.h / 2;


    // --------------------------------------------------
    // Fixed support
    // --------------------------------------------------

    ctx.fillStyle = "#536579";

    ctx.fillRect(
        x - 105,
        32,
        210,
        8
    );

    ctx.strokeStyle = "#a0acb9";
    ctx.lineWidth = 2;

    for (let i = 0; i < 11; i++) {

        ctx.beginPath();

        ctx.moveTo(x - 105 + i * 21, 40);
        ctx.lineTo(x - 112 + i * 21, 52);

        ctx.stroke();
    }


    // --------------------------------------------------
    // Equilibrium reference positions
    // --------------------------------------------------

    ctx.save();

    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = "#aebbc8";
    ctx.lineWidth = 1;

    for (const y of EQ) {

        ctx.beginPath();
        ctx.moveTo(x - 115, y);
        ctx.lineTo(x + 115, y);
        ctx.stroke();
    }

    ctx.restore();


    // --------------------------------------------------
    // Springs
    // --------------------------------------------------

    const s1 = springProperties(P.k1);
    const s2 = springProperties(P.k2);

    drawSpring(
        x,
        40,
        topEnd,
        s1.amplitude,
        s1.coils,
        s1.width,
        "#2877b9"
    );

    drawSpring(
        x,
        middleStart,
        middleEnd,
        s2.amplitude,
        s2.coils,
        s2.width,
        "#2877b9"
    );


    // --------------------------------------------------
    // Mass blocks
    // --------------------------------------------------

    ctx.fillStyle = "#2877b9";

    ctx.fillRect(
        x - d1.w / 2,
        y1 - d1.h / 2,
        d1.w,
        d1.h
    );

    ctx.fillStyle = "#e69b32";

    ctx.fillRect(
        x - d2.w / 2,
        y2 - d2.h / 2,
        d2.w,
        d2.h
    );


    // --------------------------------------------------
    // Mass labels
    // --------------------------------------------------

    ctx.fillStyle = "white";
    ctx.font = "bold 15px Arial";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.fillText("m₁", x, y1);
    ctx.fillText("m₂", x, y2);


    // --------------------------------------------------
    // Spring labels
    // --------------------------------------------------

    ctx.font = "12px Arial";
    ctx.fillStyle = "#526477";
    ctx.textAlign = "left";

    ctx.fillText(
        `k₁ = ${P.k1.toPrecision(4)} N/m`,
        x + 115,
        (40 + topEnd) / 2
    );

    ctx.fillText(
        `k₂ = ${P.k2.toPrecision(4)} N/m`,
        x + 115,
        (middleStart + middleEnd) / 2
    );


    // --------------------------------------------------
    // Equilibrium labels
    // --------------------------------------------------

    ctx.font = "11px Arial";
    ctx.fillStyle = "#77889a";
    ctx.textAlign = "left";

    ctx.fillText(
        "Equilibrium m₁",
        8,
        EQ[0] - 8
    );

    ctx.fillText(
        "Equilibrium m₂",
        8,
        EQ[1] - 8
    );


    // --------------------------------------------------
    // Displacement labels
    // --------------------------------------------------

    ctx.fillStyle = "#526477";

    ctx.fillText(
        `u₁ = ${u[0].toFixed(5)} m`,
        8,
        EQ[0] + 22
    );

    ctx.fillText(
        `u₂ = ${u[1].toFixed(5)} m`,
        8,
        EQ[1] + 22
    );


    // --------------------------------------------------
    // Visual scale
    // --------------------------------------------------

    ctx.textAlign = "right";

    ctx.fillText(
        `Scale: 1 m = ${visualScale} px`,
        w - 10,
        h - 10
    );

}


// ======================================================
// DRAW DISPLACEMENT GRAPH
// ======================================================

function drawGraph() {

    const {w, h} = resizeCanvas(graph, gctx);

    gctx.clearRect(0, 0, w, h);

    const left = 52;
    const right = w - 14;

    const top = 16;
    const bottom = h - 30;

    const gw = right - left;
    const gh = bottom - top;

    if (gw <= 0 || gh <= 0) {
        return;
    }

    const selectedWindow =
        document.getElementById("timeWindow").value;

    const slowPeriod = 2 * Math.PI / Math.min(W1, W2);

    const windowSeconds =
        selectedWindow === "auto"
            ? 2 * slowPeriod
            : Number(selectedWindow);

    const end = Math.max(windowSeconds, simTime);
    const start = Math.max(0, end - windowSeconds);

    const envelope = displacementEnvelope();

    const selectedRange =
        document.getElementById("verticalRange").value;

    const maxV =
        selectedRange === "auto"
            ? Math.max(
                0.005,
                envelope[0],
                envelope[1]
            ) * 1.15
            : Number(selectedRange);

    const zero = top + gh / 2;


    // --------------------------------------------------
    // Grid
    // --------------------------------------------------

    gctx.strokeStyle = "#e2e8ef";
    gctx.lineWidth = 1;

    for (let i = 0; i <= 4; i++) {

        const y = top + gh * i / 4;

        gctx.beginPath();
        gctx.moveTo(left, y);
        gctx.lineTo(right, y);
        gctx.stroke();
    }


    // --------------------------------------------------
    // Zero axis
    // --------------------------------------------------

    gctx.strokeStyle = "#8797a7";

    gctx.beginPath();
    gctx.moveTo(left, zero);
    gctx.lineTo(right, zero);
    gctx.stroke();


    // --------------------------------------------------
    // Axis labels
    // --------------------------------------------------

    gctx.fillStyle = "#657589";
    gctx.font = "11px Arial";
    gctx.textAlign = "right";

    gctx.fillText(maxV.toFixed(3), left - 5, top + 5);
    gctx.fillText("0", left - 5, zero + 4);
    gctx.fillText((-maxV).toFixed(3), left - 5, bottom);

    gctx.textAlign = "center";

    gctx.fillText(
        "Time (s)",
        (left + right) / 2,
        h - 5
    );


    // --------------------------------------------------
    // Clip curves to graph area
    // --------------------------------------------------

    gctx.save();

    gctx.beginPath();
    gctx.rect(left, top, gw, gh);
    gctx.clip();


    // --------------------------------------------------
    // Theoretical response
    // --------------------------------------------------

    function plot(index, color) {

        const samples = 500;

        gctx.beginPath();

        for (let j = 0; j <= samples; j++) {

            const t =
                start + (end - start) * j / samples;

            const u = response(t);

            const value = u[index];

            const x =
                left + (t - start) / (end - start) * gw;

            const y =
                zero - value / maxV * gh / 2;

            if (j === 0) {
                gctx.moveTo(x, y);
            } else {
                gctx.lineTo(x, y);
            }
        }

        gctx.strokeStyle = color;
        gctx.lineWidth = 2.1;
        gctx.stroke();
    }

    plot(0, "#2877b9");
    plot(1, "#e69b32");


    // --------------------------------------------------
    // Current time marker
    // --------------------------------------------------

    if (simTime >= start && simTime <= end) {

        const x =
            left + (simTime - start) / (end - start) * gw;

        gctx.strokeStyle = "#263445";
        gctx.setLineDash([4, 4]);

        gctx.beginPath();
        gctx.moveTo(x, top);
        gctx.lineTo(x, bottom);
        gctx.stroke();

        gctx.setLineDash([]);
    }

    gctx.restore();
}


// ======================================================
// UPDATE READINGS
// ======================================================

function updateReadings(u) {

    document.getElementById("clock").textContent =
        simTime.toFixed(3) + " s";

    document.getElementById("u1").textContent =
        u[0].toFixed(5) + " m";

    document.getElementById("u2").textContent =
        u[1].toFixed(5) + " m";
}


// ======================================================
// RENDER
// ======================================================

function renderAll(u = current) {

    current = [u[0], u[1]];

    drawSystem(current);
    drawGraph();
    updateReadings(current);
}


// ======================================================
// STATUS
// ======================================================

function setStatus(message) {

    document.getElementById("status").textContent =
        "● " + message;
}


// ======================================================
// INITIAL PREPARATION
// ======================================================

function prepareInitial() {

    playing = false;
    simTime = 0;
    lastFrame = null;

    state = "equilibrium-hold";

    prepStart = null;
    equilibriumStart = null;

    current = [0, 0];

    setStatus("Equilibrium position");

    renderAll([0, 0]);

    requestAnimationFrame(holdEquilibriumFrame);
}


function holdEquilibriumFrame(timestamp) {

    if (state !== "equilibrium-hold") {
        return;
    }

    if (equilibriumStart === null) {
        equilibriumStart = timestamp;
    }

    renderAll([0, 0]);

    if (timestamp - equilibriumStart < equilibriumHold) {

        requestAnimationFrame(holdEquilibriumFrame);

    } else {

        state = "preparing";

        setStatus("Preparing initial configuration");

        requestAnimationFrame(prepareFrame);
    }
}


// ======================================================
// TRANSITION TO INITIAL CONDITION
// ======================================================

function prepareFrame(timestamp) {

    if (state !== "preparing") {
        return;
    }

    if (prepStart === null) {
        prepStart = timestamp;
    }

    const p = Math.min(
        1,
        (timestamp - prepStart) / prepDuration
    );

    const eased = p * p * (3 - 2 * p);

    // IMPORTANT:
    // Use response(0), not C alone.
    // This includes the D coefficient and respects mode selection.
    const target = response(0);

    renderAll([
        target[0] * eased,
        target[1] * eased
    ]);

    if (p < 1) {

        requestAnimationFrame(prepareFrame);

    } else {

        state = "ready";

        simTime = 0;

        current = target;

        setStatus("Ready - waiting for Play");

        renderAll(current);
    }
}


// ======================================================
// MAIN ANIMATION
// ======================================================

function animate(timestamp) {

    if (!playing || state !== "playing") {
        return;
    }

    if (lastFrame === null) {
        lastFrame = timestamp;
    }

    const dt = Math.min(
        (timestamp - lastFrame) / 1000,
        0.05
    );

    lastFrame = timestamp;

    simTime += dt * speed;

    // Both masses use the same theoretical response.
    const u = response(simTime);

    current = u;

    renderAll(u);

    requestAnimationFrame(animate);
}


// ======================================================
// PLAY
// ======================================================

document.getElementById("play").onclick = () => {

    if (playing) {
        return;
    }

    // Prevent playing before initial preparation is complete.
    if (state !== "ready" && state !== "paused") {
        return;
    }

    playing = true;
    state = "playing";
    lastFrame = null;

    setStatus("Running");

    requestAnimationFrame(animate);
};


// ======================================================
// PAUSE
// ======================================================

document.getElementById("pause").onclick = () => {

    if (!playing) {
        return;
    }

    playing = false;
    lastFrame = null;
    state = "paused";

    setStatus("Paused");
};


// ======================================================
// RESET
// ======================================================

document.getElementById("reset").onclick = () => {

    mode = document.getElementById("mode").value;

    u0 = [P.u10, P.u20];
    v0 = [P.v10, P.v20];

    coeff = makeCoefficients(u0, v0);

    prepareInitial();
};


// ======================================================
// SPEED
// ======================================================

document.getElementById("speed").onchange = event => {

    speed = Number(event.target.value);
};


// ======================================================
// VISUAL ZOOM
// ======================================================

document.getElementById("visualZoom").onchange = event => {

    visualScale = Number(event.target.value);

    renderAll(current);
};


// ======================================================
// GRAPH CONTROLS
// ======================================================

document.getElementById("timeWindow").onchange = drawGraph;

document.getElementById("verticalRange").onchange = drawGraph;


// ======================================================
// MODE SELECTION
// ======================================================

document.getElementById("mode").onchange = event => {

    mode = event.target.value;

    prepareInitial();
};


// ======================================================
// POINTER POSITION
// ======================================================

function pointerPosition(event) {

    const rect = canvas.getBoundingClientRect();

    return {
        x: event.clientX - rect.left,
        y: event.clientY - rect.top
    };
}


// ======================================================
// START DRAG
// ======================================================

canvas.addEventListener("pointerdown", event => {

    if (
        playing
        || state === "preparing"
        || state === "equilibrium-hold"
        || state === "initializing"
    ) {
        return;
    }

    const p = pointerPosition(event);

    const x = canvas.clientWidth / 2;

    const y1 = EQ[0] - current[0] * visualScale;
    const y2 = EQ[1] - current[1] * visualScale;

    const d1 = massDimensions(0);
    const d2 = massDimensions(1);

    if (
        Math.abs(p.x - x) <= d1.w / 2 + 12
        && Math.abs(p.y - y1) <= d1.h / 2 + 12
    ) {
        dragIndex = 0;

    } else if (
        Math.abs(p.x - x) <= d2.w / 2 + 12
        && Math.abs(p.y - y2) <= d2.h / 2 + 12
    ) {
        dragIndex = 1;
    }

    if (dragIndex >= 0) {

        canvas.classList.add("dragging");

        canvas.setPointerCapture(event.pointerId);
    }
});


// ======================================================
// DRAG MASS
// ======================================================

canvas.addEventListener("pointermove", event => {

    if (dragIndex < 0) {
        return;
    }

    const p = pointerPosition(event);

    const index = dragIndex;

    const displacement =
        (EQ[index] - p.y) / visualScale;

    // Keep the other mass at its current displacement.
    u0 = [current[0], current[1]];

    u0[index] = displacement;

    // Dragging establishes a new initial configuration.
    v0 = [0, 0];

    coeff = makeCoefficients(u0, v0);

    mode = "combined";

    document.getElementById("mode").value = "combined";

    simTime = 0;
    playing = false;
    lastFrame = null;

    state = "ready";

    current = [u0[0], u0[1]];

    setStatus("Manual configuration - Ready");

    renderAll(current);

    updateInverse();
});


// ======================================================
// END DRAG
// ======================================================

function endDrag() {

    dragIndex = -1;

    canvas.classList.remove("dragging");
}

canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);


// ======================================================
// INVERSE MASS ESTIMATION
// ======================================================

function updateInverse() {

    const a1 = Number(
        document.getElementById("a1").value
    );

    const a2 = Number(
        document.getElementById("a2").value
    );

    // Force components:
    // F1 = -(k1+k2)u1 + k2*u2
    // F2 = k2*u1 - k2*u2

    const force1 =
        -(P.k1 + P.k2) * u0[0]
        + P.k2 * u0[1];

    const force2 =
        P.k2 * u0[0]
        - P.k2 * u0[1];

    const tolerance = 1e-10;

    let message =
        `Current configuration: `
        + `u₁ = ${u0[0].toFixed(6)} m; `
        + `u₂ = ${u0[1].toFixed(6)} m<br>`;

    if (
        !Number.isFinite(a1)
        || !Number.isFinite(a2)
        || Math.abs(a1) < tolerance
        || Math.abs(a2) < tolerance
    ) {

        message +=
            "Massa belum dapat ditentukan. "
            + "Percepatan a₁ dan a₂ harus terukur "
            + "dan tidak nol.";

    } else {

        const mass1 = force1 / a1;
        const mass2 = force2 / a2;

        if (
            mass1 > 0
            && mass2 > 0
            && Number.isFinite(mass1)
            && Number.isFinite(mass2)
        ) {

            message +=
                `Estimated m₁ = <b>${mass1.toFixed(6)} kg</b><br>`
                + `Estimated m₂ = <b>${mass2.toFixed(6)} kg</b>`;

        } else {

            message +=
                "Tidak ditemukan pasangan massa positif "
                + "untuk konfigurasi dan percepatan tersebut.";
        }
    }

    document.getElementById("inverseResult").innerHTML = message;
}


// ======================================================
// INVERSE INPUT EVENTS
// ======================================================

document.getElementById("a1").addEventListener(
    "input",
    updateInverse
);

document.getElementById("a2").addEventListener(
    "input",
    updateInverse
);


// ======================================================
// WINDOW RESIZE
// ======================================================

window.addEventListener("resize", () => {
    renderAll(current);
});


// ======================================================
// INITIALIZATION
// ======================================================

updateInverse();

prepareInitial();

</script>

</body>
</html>
"""


# ============================================================
# 16. INJECT PYTHON PARAMETERS
# ============================================================

html_code = (
    html_code
    .replace("__PARAMS__", params_json)
    .replace("__A1__", f"{manual_a1:.6g}")
    .replace("__A2__", f"{manual_a2:.6g}")
)


# ============================================================
# 17. INTERACTIVE SIMULATION
# ============================================================

st.divider()

st.header("5. Interactive Mechanical Simulation")

st.caption(
    "Animasi, pembacaan perpindahan, dan grafik menggunakan "
    "fungsi respons modal yang sama. Ubah parameter pada sidebar "
    "untuk menghitung ulang frekuensi, bentuk modus, dan respons sistem."
)

components.html(
    html_code,
    height=1800,
    scrolling=True,
)


# ============================================================
# 18. MODEL ASSUMPTIONS
# ============================================================

with st.expander("Model assumptions and interpretation"):

    st.markdown(
        """
        **Model assumptions**

        1. Dua massa dan dua pegas linear.
        2. Tidak ada redaman.
        3. Tidak ada gaya luar.
        4. Gravitasi tidak dimodelkan secara eksplisit.
        5. Perpindahan diukur relatif terhadap posisi kesetimbangan.
        6. Persamaan gerak adalah `M ü + K u = 0`.

        **Interpretasi visual**

        - Posisi massa ditentukan dari perpindahan hasil solusi modal.
        - Zoom hanya mengubah skala gambar.
        - Ukuran blok massa dan ketebalan garis pegas adalah representasi
          visual parameter, bukan ukuran fisik aktual.
        - Grafik dan animasi mengambil nilai dari fungsi respons yang sama.

        **Interpretasi mode**

        - Combined modes menampilkan superposisi kedua modus.
        - Mode 1 only menampilkan kontribusi modus pertama.
        - Mode 2 only menampilkan kontribusi modus kedua.
        - Jika kondisi awal tidak searah dengan satu bentuk modus,
          tampilan satu modus hanya menunjukkan komponen modal terpilih.

        **Inverse configuration**

        Posisi saja tidak cukup untuk menentukan massa. Estimasi massa
        memerlukan percepatan sesaat yang terukur dan harus berasal
        dari konfigurasi dinamis yang sama.
        """
    )
