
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
    """Solve K phi = omega^2 M phi."""

    values = (m1, m2, k1, k2)

    if not all(np.isfinite(values)) or min(values) <= 0:
        raise ValueError(
            "Massa dan konstanta pegas harus positif dan berhingga."
        )

    mass_matrix = np.diag([m1, m2]).astype(float)

    stiffness_matrix = np.array(
        [
            [k1 + k2, -k2],
            [-k2, k2],
        ],
        dtype=float,
    )

    inv_sqrt_mass = np.diag(
        [1.0 / math.sqrt(m1), 1.0 / math.sqrt(m2)]
    )

    normalized = (
        inv_sqrt_mass
        @ stiffness_matrix
        @ inv_sqrt_mass
    )

    eigenvalues, eigenvectors_normalized = np.linalg.eigh(
        normalized
    )

    if np.any(eigenvalues <= 0):
        raise ValueError(
            "Sistem tidak menghasilkan eigenvalue positif."
        )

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


# ============================================================
# 2A. INVERSE ANALYSIS: FIND SPRING CONSTANTS
# ============================================================

def inverse_springs_from_masses(m1, m2, f1, f2):
    """
    Find all positive (k1, k2) pairs matching two natural frequencies.

    Derived equation:

    (m1+m2)*k2^2
    - m1*m2*(lam1+lam2)*k2
    + m2*product = 0

    where:

    product = m1*m2*lam1*lam2
    """

    values = (m1, m2, f1, f2)

    if not all(np.isfinite(values)):
        return []

    if min(values) <= 0 or f1 >= f2:
        return []

    lam1 = (2.0 * math.pi * f1) ** 2
    lam2 = (2.0 * math.pi * f2) ** 2

    # Product relation:
    # k1*k2 = m1*m2*lam1*lam2
    product = m1 * m2 * lam1 * lam2

    # Correct quadratic coefficients.
    a = m1 + m2
    b = -m1 * m2 * (lam1 + lam2)
    c = m2 * product

    discriminant = b**2 - 4.0 * a * c

    # Allow a very small negative value caused by floating-point error.
    tolerance = 1e-12 * max(
        b**2,
        abs(4.0 * a * c),
        1.0,
    )

    if discriminant < -tolerance:
        return []

    discriminant = max(0.0, discriminant)

    sqrt_disc = math.sqrt(discriminant)

    # Numerically stable quadratic solution.
    q = -0.5 * (
        b + math.copysign(sqrt_disc, b)
    )

    if abs(q) < 1e-15:
        roots = [-b / (2.0 * a)]
    else:
        roots = [
            q / a,
            c / q,
        ]

    solutions = []

    for root in roots:

        k2 = float(root)

        if not np.isfinite(k2) or k2 <= 0:
            continue

        k1 = product / k2

        if not np.isfinite(k1) or k1 <= 0:
            continue

        try:
            check = solve_system(
                m1,
                m2,
                k1,
                k2,
            )

        except (ValueError, np.linalg.LinAlgError):
            continue

        calculated = check["frequency"]

        target = np.array(
            [f1, f2],
            dtype=float,
        )

        error = float(
            np.max(np.abs(calculated - target))
        )

        # Relative and absolute validation.
        if np.allclose(
            calculated,
            target,
            rtol=1e-7,
            atol=1e-9,
        ):
            solutions.append({
                "k1": float(k1),
                "k2": float(k2),
                "error": error,
            })

    # Remove numerical duplicate solutions.
    unique = []

    for item in sorted(
        solutions,
        key=lambda x: x["k2"],
    ):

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
# 2B. INVERSE ANALYSIS: FIND MASSES
# ============================================================

def inverse_masses_from_springs(k1, k2, f1, f2):
    """Find all positive (m1, m2) pairs matching two natural frequencies."""

    if (
        not all(np.isfinite((k1, k2, f1, f2)))
        or min(k1, k2, f1, f2) <= 0
        or f1 >= f2
    ):
        return []

    lam1 = (2.0 * math.pi * f1) ** 2
    lam2 = (2.0 * math.pi * f2) ** 2

    product = k1 * k2 / (lam1 * lam2)

    # (k1+k2)m2²
    # - product*(lam1+lam2)m2
    # + product*k2 = 0

    roots = np.roots([
        k1 + k2,
        -product * (lam1 + lam2),
        product * k2,
    ])

    solutions = []

    for root in roots:

        if abs(float(np.imag(root))) > 1e-8:
            continue

        m2 = float(np.real(root))

        if m2 <= 0:
            continue

        m1 = product / m2

        if not np.isfinite(m1) or m1 <= 0:
            continue

        try:
            check = solve_system(
                m1,
                m2,
                k1,
                k2,
            )

        except (ValueError, np.linalg.LinAlgError):
            continue

        error = float(
            np.max(
                np.abs(
                    check["frequency"] - [f1, f2]
                )
            )
        )

        if np.allclose(
            check["frequency"],
            [f1, f2],
            rtol=1e-7,
            atol=1e-9,
        ):
            solutions.append({
                "m1": float(m1),
                "m2": float(m2),
                "error": error,
            })

    # Remove numerical duplicates.
    unique = []

    for item in sorted(
        solutions,
        key=lambda x: x["m2"],
    ):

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
# 2C. MODAL COEFFICIENTS
# ============================================================

def modal_coefficients(result, u0, v0):
    """Return C and D for the general modal solution."""

    phi = result["modes"]
    omega = result["omega"]

    C = np.linalg.solve(
        phi,
        np.asarray(u0, dtype=float),
    )

    D = (
        np.linalg.solve(
            phi,
            np.asarray(v0, dtype=float),
        )
        / omega
    )

    return C, D


def format_vector(values, digits=6):
    return ", ".join(
        f"{float(value):.{digits}g}"
        for value in values
    )


# ============================================================
# 3. SIDEBAR: ANALYSIS AND PARAMETERS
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
            m1,
            m2,
            f1_input,
            f2_input,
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
            k1,
            k2,
            f1_input,
            f2_input,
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
# 3A. INITIAL CONDITIONS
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
# 3B. MANUAL CONFIGURATION
# ============================================================

st.sidebar.divider()

st.sidebar.subheader("Manual Configuration / Inverse")

st.sidebar.caption(
    "Geser massa pada gambar untuk mengubah u1 dan u2. "
    "Untuk mencari massa dari konfigurasi, percepatan sesaat "
    "juga diperlukan."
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
# 4. SOLVE SYSTEM AND GENERAL SOLUTION
# ============================================================

try:

    result = solve_system(
        m1,
        m2,
        k1,
        k2,
    )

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
# 5. NUMERICAL RESULTS
# ============================================================

st.divider()

st.header("1. Numerical Results")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Natural frequency f₁",
    f"{frequency[0]:.6f} Hz",
)

c2.metric(
    "Natural frequency f₂",
    f"{frequency[1]:.6f} Hz",
)

c3.metric(
    "Angular frequency ω₁",
    f"{omega[0]:.6f} rad/s",
)

c4.metric(
    "Angular frequency ω₂",
    f"{omega[1]:.6f} rad/s",
)


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Mass m₁",
    f"{m1:.6g} kg",
)

c2.metric(
    "Mass m₂",
    f"{m2:.6g} kg",
)

c3.metric(
    "Spring k₁",
    f"{k1:.6g} N/m",
)

c4.metric(
    "Spring k₂",
    f"{k2:.6g} N/m",
)


if analysis == "Inverse Analysis":

    st.success(
        "Parameter inverse berhasil divalidasi dengan forward solver. "
        f"Frekuensi hasil validasi: "
        f"{frequency[0]:.6f} Hz dan {frequency[1]:.6f} Hz."
    )

    if inverse_type == "Find spring constants":

        st.subheader("Inverse Solution Details")

        for index, solution in enumerate(solutions):

            st.write(
                f"**Solution {index + 1}:** "
                f"k₁ = {solution['k1']:.8g} N/m, "
                f"k₂ = {solution['k2']:.8g} N/m"
            )

            st.caption(
                f"Maximum frequency error: "
                f"{solution['error']:.3e} Hz"
            )


# ============================================================
# 6. MODE SHAPES
# ============================================================

st.subheader("2. Mode Shapes")

col1, col2 = st.columns(2)

col1.write(
    f"**Mode 1:** `[1, {modes[1, 0]:.7g}]`"
)

col2.write(
    f"**Mode 2:** `[1, {modes[1, 1]:.7g}]`"
)


# ============================================================
# 7. MATHEMATICAL MODEL
# ============================================================

st.subheader("3. Mathematical Model")

st.latex(
    r"M\ddot{\mathbf{u}}+K\mathbf{u}=\mathbf{0}"
)

st.latex(
    rf"M=\begin{{bmatrix}}"
    rf"{m1:.6g}&0\\"
    rf"0&{m2:.6g}"
    rf"\end{{bmatrix}},"
    rf"\qquad "
    rf"K=\begin{{bmatrix}}"
    rf"{k1+k2:.6g}&{-k2:.6g}\\"
    rf"{-k2:.6g}&{k2:.6g}"
    rf"\end{{bmatrix}}"
)

st.latex(
    r"\det(K-\omega^2M)=0"
)


# ============================================================
# 8. GENERAL SOLUTION
# ============================================================

st.subheader("4. General Solution")

st.caption(
    "Solusi berikut menggunakan kondisi awal yang dimasukkan pada sidebar."
)

st.latex(
    r"\mathbf{u}(t)=\sum_{i=1}^{2}\boldsymbol{\phi}_i"
    r"\left[C_i\cos(\omega_i t)+D_i\sin(\omega_i t)\right]"
)

st.write(
    f"Koefisien C: `[{format_vector(C)}]`"
)

st.write(
    f"Koefisien D: `[{format_vector(D)}]`"
)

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
# 9. DATA FOR THE INTERACTIVE CANVAS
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
# 10. HTML / JAVASCRIPT SIMULATION ENGINE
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
    background: #fff;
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
    gap: 8px;
    align-items: center;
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
    font-size: 18px;
    overflow-wrap: anywhere;
}

canvas {
    width: 100%;
    display: block;
}

#system {
    height: 430px;
    touch-action: none;
    cursor: grab;
}

#system.dragging {
    cursor: grabbing;
}

#graph {
    height: 290px;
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
}

@media(max-width:520px) {

    .readings {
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
style="
display:none;
background:#fff1f0;
border:1px solid #d93025;
color:#8b1e18;
padding:12px;
border-radius:8px;
margin-bottom:12px;
font:13px Arial,sans-serif;
white-space:pre-wrap;
">
</div>

<script>

window.addEventListener("error", function(event) {

    const box = document.getElementById("jsError");

    if (box) {

        box.style.display = "block";

        box.textContent =
            "JavaScript error: " +
            (event.message || "Unknown error") +
            (event.filename ? "\nFile: " + event.filename : "") +
            (event.lineno ? "\nLine: " + event.lineno : "");

    }

});

window.addEventListener("unhandledrejection", function(event) {

    const box = document.getElementById("jsError");

    if (box) {

        box.style.display = "block";

        box.textContent =
            "JavaScript promise error: " +
            String(event.reason);

    }

});

</script>


<!-- ======================================================
     SIMULATION CONTROL
====================================================== -->

<div class="panel">

    <h3>Simulation Control</h3>

    <div class="controls">

        <button id="play">▶ Play</button>

        <button id="pause" class="secondary">
            ❚❚ Pause
        </button>

        <button id="reset" class="secondary">
            ↺ Reset
        </button>

        <select id="mode">

            <option value="combined">
                Combined modes
            </option>

            <option value="1">
                Mode 1 only
            </option>

            <option value="2">
                Mode 2 only
            </option>

        </select>

        <select id="speed">

            <option value="0.25">0.25×</option>
            <option value="0.5">0.5×</option>
            <option value="1" selected>1×</option>
            <option value="1.5">1.5×</option>
            <option value="2">2×</option>
            <option value="3">3×</option>

        </select>

        <span class="status" id="status">
            ● Equilibrium
        </span>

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

    <p class="note">
        Urutan: posisi kesetimbangan → transisi ke kondisi awal
        → Ready → Play. Transisi awal hanya visual, sedangkan
        osilasi setelah Play mengikuti solusi persamaan diferensial.
    </p>

</div>


<!-- ======================================================
     LIVE MECHANICAL SYSTEM
====================================================== -->

<div class="panel">

    <h3>Live Mechanical System</h3>

    <div class="controls" style="margin-bottom:8px">

        <label class="note">
            Visual scale

            <select id="visualZoom">

                <option value="100">1 m = 100 px</option>
                <option value="200" selected>1 m = 200 px</option>
                <option value="400">1 m = 400 px</option>
                <option value="800">1 m = 800 px</option>

            </select>

        </label>

        <span class="note">
            Zoom hanya mengubah tampilan, bukan hasil perhitungan.
        </span>

    </div>

    <canvas id="system"></canvas>

    <div class="legend">

        <span>
            <i class="dot" style="background:#2877b9"></i>
            Mass 1
        </span>

        <span>
            <i class="dot" style="background:#e69b32"></i>
            Mass 2
        </span>

        <span>
            Garis putus-putus = posisi kesetimbangan
        </span>

    </div>

    <p class="note">
        Seret bagian massa ketika Ready atau Paused untuk
        mengubah simpangan. Posisi massa mengikuti u₁ dan u₂
        dengan skala visual yang dipilih. Contoh: pada
        1 m = 200 px, simpangan 0,05 m ditampilkan 10 px.
        Gunakan Visual scale untuk memperbesar atau
        memperkecil tampilan tanpa mengubah nilai fisik.
    </p>

</div>


<!-- ======================================================
     LIVE DISPLACEMENT RESPONSE
====================================================== -->

<div class="panel">

    <h3>Live Displacement Response</h3>

    <div class="controls" style="margin-bottom:8px">

        <label class="note">
            Time window

            <select id="timeWindow">

                <option value="auto" selected>
                    Auto (2 slow periods)
                </option>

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

        <span class="note">
            Pilih rentang agar perubahan kecil terlihat dan
            amplitudo tetap terbaca dalam satuan meter.
        </span>

    </div>

    <canvas id="graph"></canvas>

    <div class="legend">

        <span>
            <i class="dot" style="background:#2877b9"></i>
            u₁(t)
        </span>

        <span>
            <i class="dot" style="background:#e69b32"></i>
            u₂(t)
        </span>

        <span>
            Kurva teori dihitung dari solusi modal;
            garis vertikal menunjukkan waktu simulasi.
        </span>

    </div>

</div>


<!-- ======================================================
     MANUAL CONFIGURATION / INVERSE MASS
====================================================== -->

<div class="panel">

    <h3>Manual Configuration - Inverse Mass Estimation</h3>

    <div class="inverse-grid">

        <label class="note">
            Acceleration a₁ (m/s²)

            <br>

            <input
                id="a1"
                type="number"
                step="0.01"
                value="__A1__"
            >

        </label>

        <label class="note">
            Acceleration a₂ (m/s²)

            <br>

            <input
                id="a2"
                type="number"
                step="0.01"
                value="__A2__"
            >

        </label>

    </div>

    <p class="note">
        Massa dihitung dari konfigurasi hasil drag dan
        percepatan yang dimasukkan, dengan asumsi tidak
        ada gaya luar: M ü + K u = 0.
        Posisi saja tidak cukup untuk menentukan massa.
    </p>

    <div class="inverse-result" id="inverseResult">
        Geser salah satu massa untuk mengatur konfigurasi,
        lalu masukkan percepatannya.
    </div>

</div>


<!-- ======================================================
     JAVASCRIPT SIMULATION ENGINE
====================================================== -->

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

let mode = "combined";

let playing = false;
let simTime = 0;
let speed = 1;
let lastFrame = null;

let state = "equilibrium";

let prepStart = null;
let prepDuration = 850;

let equilibriumStart = null;
let equilibriumHold = 900;

let u0 = [P.u10, P.u20];
let v0 = [P.v10, P.v20];

let current = [0, 0];

let history = [];
let dragIndex = -1;

let coeff = makeCoefficients(u0, v0);

const maxHistory = 1400;

let visibleTime = 8;
let visualScale = 200;
let verticalLimit = 0.1;

const eq = [130, 340];

const baseMassH = 42;
const baseMassW = 104;


// ======================================================
// MASS DIMENSIONS
// ======================================================

function massDimensions(index) {

    const masses = [P.m1, P.m2];

    const reference = Math.sqrt(
        (P.m1 + P.m2) / 2
    );

    const factor = Math.max(
        0.75,
        Math.min(
            1.35,
            Math.sqrt(masses[index]) / reference
        )
    );

    return {
        w: baseMassW * factor,
        h: baseMassH * factor
    };

}


// ======================================================
// DISPLACEMENT ENVELOPE
// ======================================================

function displacementEnvelope() {

    const result = [0, 0];

    const activeModes =
        mode === "1"
            ? [0]
            : mode === "2"
                ? [1]
                : [0, 1];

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
// MODAL COEFFICIENTS
// ======================================================

function makeCoefficients(u, v) {

    const det =
        PHI[0][0] * PHI[1][1]
        - PHI[0][1] * PHI[1][0];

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

    const qv = [

        (
            v[0] * PHI[1][1]
            - v[1] * PHI[0][1]
        ) / det,

        (
            PHI[0][0] * v[1]
            - PHI[1][0] * v[0]
        ) / det

    ];

    return {

        C,

        D: [
            qv[0] / W1,
            qv[1] / W2
        ]

    };

}


// ======================================================
// RESPONSE FUNCTION
// ======================================================

function response(t) {

    const q = [];

    for (let i = 0; i < 2; i++) {

        const wi = i === 0 ? W1 : W2;

        q[i] =
            coeff.C[i] * Math.cos(wi * t)
            + coeff.D[i] * Math.sin(wi * t);

    }

    let first =
        PHI[0][0] * q[0]
        + PHI[0][1] * q[1];

    let second =
        PHI[1][0] * q[0]
        + PHI[1][1] * q[1];

    if (mode === "1") {

        first = PHI[0][0] * q[0];
        second = PHI[1][0] * q[0];

    } else if (mode === "2") {

        first = PHI[0][1] * q[1];
        second = PHI[1][1] * q[1];

    }

    return [first, second];

}


// ======================================================
// MODE SELECTION
// ======================================================

function setMode(next) {

    mode = next;

    const status =
        mode === "combined"
            ? "Combined modes"
            : `Mode ${mode} only`;

    document.getElementById("status").textContent =
        "● " + status + " - Ready";

    renderAll();

}


// ======================================================
// CANVAS RESIZE
// ======================================================

function resize(c, context) {

    const r = c.getBoundingClientRect();

    const d = window.devicePixelRatio || 1;

    c.width = Math.max(
        1,
        Math.round(r.width * d)
    );

    c.height = Math.max(
        1,
        Math.round(r.height * d)
    );

    context.setTransform(
        d,
        0,
        0,
        d,
        0,
        0
    );

    return {
        w: r.width,
        h: r.height
    };

}


// ======================================================
// SPRING DRAWING
// ======================================================

function spring(x, y1, y2, amplitude = 8, coils = 10) {

    ctx.beginPath();

    ctx.moveTo(x, y1);

    const length = y2 - y1;

    for (let i = 1; i <= coils * 2; i++) {

        const y =
            y1 + length * i / (coils * 2 + 1);

        ctx.lineTo(
            x + (i % 2 ? amplitude : -amplitude),
            y
        );

    }

    ctx.lineTo(x, y2);

    ctx.stroke();

}


// ======================================================
// DRAW MECHANICAL SYSTEM
// ======================================================

function drawSystem(u) {

    const {w, h} = resize(canvas, ctx);

    ctx.clearRect(0, 0, w, h);

    const x = w / 2;

    const y1 = eq[0] - u[0] * visualScale;
    const y2 = eq[1] - u[1] * visualScale;

    const d1 = massDimensions(0);
    const d2 = massDimensions(1);


    // Support

    ctx.fillStyle = "#536579";

    ctx.fillRect(
        x - 100,
        28,
        200,
        7
    );


    // Wall hatching

    ctx.strokeStyle = "#a0acb9";
    ctx.lineWidth = 2;

    for (let i = 0; i < 10; i++) {

        ctx.beginPath();

        ctx.moveTo(
            x - 100 + i * 22,
            35
        );

        ctx.lineTo(
            x - 107 + i * 22,
            47
        );

        ctx.stroke();

    }


    // Equilibrium reference lines

    ctx.setLineDash([4, 5]);

    ctx.strokeStyle = "#b7c3cf";
    ctx.lineWidth = 1;

    [eq[0], eq[1]].forEach(y => {

        ctx.beginPath();

        ctx.moveTo(x - 85, y);
        ctx.lineTo(x + 85, y);

        ctx.stroke();

    });

    ctx.setLineDash([]);


    // Springs

    ctx.strokeStyle = "#2877b9";
    ctx.lineWidth = 3;

    spring(
        x,
        35,
        y1 - d1.h / 2,
        Math.max(
            5,
            Math.min(
                11,
                5 + Math.sqrt(P.k1) / 8
            )
        )
    );

    spring(
        x,
        y1 + d1.h / 2,
        y2 - d2.h / 2,
        Math.max(
            5,
            Math.min(
                11,
                5 + Math.sqrt(P.k2) / 8
            )
        )
    );


    // Mass blocks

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


    // Mass labels

    ctx.font = "bold 15px Arial";

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.fillStyle = "white";

    ctx.fillText("m₁", x, y1);
    ctx.fillText("m₂", x, y2);


    // Spring labels

    ctx.font = "12px Arial";

    ctx.fillStyle = "#526477";

    ctx.fillText(
        `k₁ = ${P.k1.toFixed(2)} N/m`,
        x + 100,
        (35 + y1) / 2
    );

    ctx.fillText(
        `k₂ = ${P.k2.toFixed(2)} N/m`,
        x + 100,
        (y1 + y2) / 2
    );


    // Equilibrium labels

    ctx.font = "11px Arial";

    ctx.textAlign = "left";

    ctx.fillStyle = "#77889a";

    ctx.fillText(
        "Equilibrium",
        8,
        eq[0] - 7
    );

    ctx.fillText(
        "Equilibrium",
        8,
        eq[1] - 7
    );


    // Displacement labels

    ctx.fillStyle = "#66788a";

    ctx.fillText(
        `u₁ = ${u[0].toFixed(4)} m`,
        8,
        eq[0] + 24
    );

    ctx.fillText(
        `u₂ = ${u[1].toFixed(4)} m`,
        8,
        eq[1] + 24
    );


    // Visual scale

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

    const {w, h} = resize(graph, gctx);

    gctx.clearRect(0, 0, w, h);

    const left = 48;
    const right = w - 12;

    const top = 16;
    const bottom = h - 30;

    const gw = right - left;
    const gh = bottom - top;

    const envelope = displacementEnvelope();

    const selectedVertical =
        document.getElementById("verticalRange").value;

    const maxV =
        selectedVertical === "auto"
            ? Math.max(
                0.005,
                envelope[0],
                envelope[1]
            ) * 1.15
            : Number(selectedVertical);

    const zero = top + gh / 2;


    // Horizontal grid

    gctx.strokeStyle = "#e2e8ef";
    gctx.lineWidth = 1;

    for (let i = 0; i <= 4; i++) {

        const y = top + gh * i / 4;

        gctx.beginPath();

        gctx.moveTo(left, y);
        gctx.lineTo(right, y);

        gctx.stroke();

    }


    // Zero axis

    gctx.strokeStyle = "#8797a7";

    gctx.beginPath();

    gctx.moveTo(left, zero);
    gctx.lineTo(right, zero);

    gctx.stroke();


    // Axis labels

    gctx.fillStyle = "#657589";

    gctx.font = "11px Arial";

    gctx.textAlign = "right";

    gctx.fillText(
        maxV.toFixed(3),
        left - 5,
        top + 5
    );

    gctx.fillText(
        "0",
        left - 5,
        zero + 4
    );

    gctx.fillText(
        (-maxV).toFixed(3),
        left - 5,
        bottom
    );

    gctx.textAlign = "center";

    gctx.fillText(
        "Time (s)",
        (left + right) / 2,
        h - 5
    );


    // Time window

    const selectedWindow =
        document.getElementById("timeWindow").value;

    const slowPeriod =
        2 * Math.PI / Math.min(W1, W2);

    const windowSeconds =
        selectedWindow === "auto"
            ? 2 * slowPeriod
            : Number(selectedWindow);

    const end = Math.max(
        windowSeconds,
        simTime
    );

    const start = Math.max(
        0,
        end - windowSeconds
    );


    // Plot theoretical response

    function plot(index, color) {

        gctx.beginPath();

        const samples = 220;

        for (let j = 0; j <= samples; j++) {

            const t =
                start + (end - start) * j / samples;

            const val = response(t)[index];

            const x =
                left + (t - start) / (end - start) * gw;

            const y =
                zero - val / maxV * gh / 2;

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


    // Current simulation time

    if (simTime > 0) {

        const x =
            left + (simTime - start) / (end - start) * gw;

        gctx.strokeStyle = "#263445";

        gctx.setLineDash([3, 3]);

        gctx.beginPath();

        gctx.moveTo(x, top);
        gctx.lineTo(x, bottom);

        gctx.stroke();

        gctx.setLineDash([]);

    }

}


// ======================================================
// UPDATE NUMERICAL READINGS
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
// RENDER ALL COMPONENTS
// ======================================================

function renderAll(u = current) {

    current = [
        u[0],
        u[1]
    ];

    drawSystem(current);

    drawGraph();

    updateReadings(current);

}


// ======================================================
// STATUS
// ======================================================

function setStatus(text) {

    document.getElementById("status").textContent =
        "● " + text;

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

    history = [];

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

    if (
        timestamp - equilibriumStart
        < equilibriumHold
    ) {

        requestAnimationFrame(
            holdEquilibriumFrame
        );

    } else {

        state = "preparing";

        setStatus(
            "Preparing initial configuration"
        );

        requestAnimationFrame(prepareFrame);

    }

}


// ======================================================
// TRANSITION TO INITIAL CONFIGURATION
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

    const eased =
        p * p * (3 - 2 * p);


    const target =
        mode === "1"
            ? [
                PHI[0][0] * coeff.C[0],
                PHI[1][0] * coeff.C[0]
            ]
            : mode === "2"
                ? [
                    PHI[0][1] * coeff.C[1],
                    PHI[1][1] * coeff.C[1]
                ]
                : u0;


    renderAll([

        target[0] * eased,

        target[1] * eased

    ]);


    if (p < 1) {

        requestAnimationFrame(prepareFrame);

    } else {

        state = "ready";

        current = target;

        simTime = 0;

        history = [
            {
                t: 0,
                u1: current[0],
                u2: current[1]
            }
        ];

        setStatus(
            "Ready - waiting for Play"
        );

        renderAll(current);

    }

}


// ======================================================
// MAIN ANIMATION
// ======================================================

function animate(timestamp) {

    if (!playing) {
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

    const u = response(simTime);

    current = u;

    history.push({

        t: simTime,

        u1: u[0],

        u2: u[1]

    });

    if (history.length > maxHistory) {
        history.shift();
    }

    renderAll(u);

    requestAnimationFrame(animate);

}


// ======================================================
// PLAY BUTTON
// ======================================================

document.getElementById("play").onclick = () => {

    if (playing) {
        return;
    }

    if (state === "preparing") {
        return;
    }

    playing = true;

    state = "playing";

    lastFrame = null;

    setStatus("Running");

    requestAnimationFrame(animate);

};


// ======================================================
// PAUSE BUTTON
// ======================================================

document.getElementById("pause").onclick = () => {

    playing = false;

    lastFrame = null;

    state = "paused";

    setStatus("Paused");

};


// ======================================================
// RESET BUTTON
// ======================================================

document.getElementById("reset").onclick = () => {

    playing = false;

    coeff = makeCoefficients(
        [P.u10, P.u20],
        [P.v10, P.v20]
    );

    u0 = [P.u10, P.u20];

    v0 = [P.v10, P.v20];

    mode = document.getElementById("mode").value;

    document.getElementById("mode").value = mode;

    prepareInitial();

};


// ======================================================
// SPEED CONTROL
// ======================================================

document.getElementById("speed").onchange = e => {

    speed = Number(e.target.value);

};


// ======================================================
// VISUAL ZOOM
// ======================================================

document.getElementById("visualZoom").onchange = e => {

    visualScale = Number(e.target.value);

    renderAll(current);

};


// ======================================================
// GRAPH CONTROLS
// ======================================================

document.getElementById("timeWindow").onchange = () => {

    drawGraph();

};


document.getElementById("verticalRange").onchange = () => {

    drawGraph();

};


// ======================================================
// MODE CONTROL
// ======================================================

document.getElementById("mode").onchange = e => {

    playing = false;

    lastFrame = null;

    setMode(e.target.value);

    prepareInitial();

};


// ======================================================
// POINTER POSITION
// ======================================================

function pointerPosition(event) {

    const r = canvas.getBoundingClientRect();

    return {

        x: event.clientX - r.left,

        y: event.clientY - r.top

    };

}


// ======================================================
// DRAGGING MASS
// ======================================================

canvas.addEventListener(
    "pointerdown",
    event => {

        if (
            playing
            || state === "preparing"
            || state === "equilibrium-hold"
        ) {
            return;
        }

        const p = pointerPosition(event);

        const x = canvas.clientWidth / 2;

        const y1 =
            eq[0] - current[0] * visualScale;

        const y2 =
            eq[1] - current[1] * visualScale;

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

            canvas.setPointerCapture(
                event.pointerId
            );

        }

    }
);


// ======================================================
// DRAGGING MOTION
// ======================================================

canvas.addEventListener(
    "pointermove",
    event => {

        if (dragIndex < 0) {
            return;
        }

        const p = pointerPosition(event);

        const index = dragIndex;

        const displacement =
            (eq[index] - p.y) / visualScale;

        u0[index] = displacement;

        current[index] = displacement;

        v0 = [0, 0];

        coeff = makeCoefficients(
            u0,
            v0
        );

        mode = "combined";

        document.getElementById("mode").value =
            "combined";

        simTime = 0;

        state = "ready";

        setStatus(
            "Manual configuration - Ready"
        );

        renderAll(current);

        updateInverse();

    }
);


// ======================================================
// END DRAGGING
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


    // Force equations:
    //
    // m1*a1 = -(k1+k2)u1 + k2*u2
    //
    // m2*a2 = k2*u1 - k2*u2

    const F1 =
        (P.k1 + P.k2) * u0[0]
        - P.k2 * u0[1];

    const F2 =
        -P.k2 * u0[0]
        + P.k2 * u0[1];


    const tol = 1e-10;

    let message =
        `Current configuration: `
        + `u₁ = ${u0[0].toFixed(6)} m; `
        + `u₂ = ${u0[1].toFixed(6)} m<br>`;


    if (

        !Number.isFinite(a1)
        || !Number.isFinite(a2)
        || Math.abs(a1) < tol
        || Math.abs(a2) < tol

    ) {

        message +=
            "Massa belum dapat ditentukan: "
            + "a₁ dan a₂ harus terukur dan tidak nol.";

    } else {

        const mass1 = -F1 / a1;

        const mass2 = -F2 / a2;


        if (

            mass1 > 0
            && mass2 > 0
            && Number.isFinite(mass1)
            && Number.isFinite(mass2)

        ) {

            message +=
                `Estimated m₁ = `
                + `<b>${mass1.toFixed(6)} kg</b><br>`
                + `Estimated m₂ = `
                + `<b>${mass2.toFixed(6)} kg</b>`;

        } else {

            message +=
                "Tidak ada pasangan massa positif "
                + "yang memenuhi konfigurasi dan "
                + "percepatan tersebut.";

        }

    }


    document.getElementById(
        "inverseResult"
    ).innerHTML = message;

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

window.addEventListener(
    "resize",
    () => renderAll(current)
);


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
# 11. INJECT PYTHON PARAMETERS INTO HTML
# ============================================================

html_code = (
    html_code
    .replace("__PARAMS__", params_json)
    .replace("__A1__", f"{manual_a1:.6g}")
    .replace("__A2__", f"{manual_a2:.6g}")
)


# ============================================================
# 12. INTERACTIVE MECHANICAL SIMULATION
# ============================================================

st.divider()

st.header("5. Interactive Mechanical Simulation")

st.caption(
    "Ubah parameter pada sidebar untuk menghitung ulang sistem. "
    "Pegas mengikuti posisi massa; posisi kesetimbangan ditampilkan "
    "sebelum transisi ke kondisi awal dan osilasi."
)

components.html(
    html_code,
    height=1650,
    scrolling=True,
)


# ============================================================
# 13. MODEL ASSUMPTIONS AND INTERPRETATION
# ============================================================

with st.expander("Model assumptions and interpretation"):

    st.markdown(
        """
        **Asumsi model**

        1. Dua massa dan dua pegas linear.
        2. Tidak ada redaman.
        3. Tidak ada gaya luar dan gravitasi tidak dimodelkan secara eksplisit.
        4. Gerakan diukur relatif terhadap posisi kesetimbangan.
        5. Persamaan gerak: `M ü + K u = 0`.

        **Interpretasi manual inverse**

        Posisi `u1` dan `u2` saja tidak cukup untuk menentukan massa.
        Fitur inverse konfigurasi juga membutuhkan percepatan sesaat
        `a1` dan `a2`.

        Nilai percepatan yang dimasukkan harus berasal dari pengukuran
        atau kondisi dinamis yang diketahui.

        Hasil inverse tidak boleh dianggap teridentifikasi jika
        percepatannya nol atau menghasilkan massa negatif.

        **Interpretasi mode**

        Mode 1 dan Mode 2 menampilkan kontribusi masing-masing
        modus alami.

        Jika kondisi awal tidak persis searah dengan satu bentuk modus,
        mode tunggal hanya menampilkan komponen modal terpilih.

        Combined modes mempertahankan kondisi awal lengkap.
        """
    )
