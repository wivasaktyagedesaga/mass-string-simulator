
import streamlit as st
import numpy as np
import plotly.graph_objects as go


# ==================================================
# A. DEKLARASI FUNGSI PERHITUNGAN
# ==================================================

def natural_modes(m1, m2, k1, k2):
    """
    Menghitung frekuensi alami sistem dua derajat kebebasan.
    """

    A = m1 * m2
    B = m2 * k1 + (m1 + m2) * k2
    C = k1 * k2

    D = B**2 - 4 * A * C

    if D < 0:
        raise ValueError("Diskriminan bernilai negatif.")

    lambda1 = (B - np.sqrt(D)) / (2 * A)
    lambda2 = (B + np.sqrt(D)) / (2 * A)

    if lambda1 <= 0 or lambda2 <= 0:
        raise ValueError("Frekuensi alami tidak valid.")

    omega1 = np.sqrt(lambda1)
    omega2 = np.sqrt(lambda2)

    f1 = omega1 / (2 * np.pi)
    f2 = omega2 / (2 * np.pi)

    return omega1, omega2, f1, f2


def mode_shapes(m1, k1, k2, omega1, omega2):
    """
    Menghitung bentuk mode getaran kedua massa.
    """

    lambda1 = omega1**2
    lambda2 = omega2**2

    ratio1 = (k1 + k2 - m1 * lambda1) / k2
    ratio2 = (k1 + k2 - m1 * lambda2) / k2

    mode1 = np.array([1.0, ratio1])
    mode2 = np.array([1.0, ratio2])

    return mode1, mode2


def displacement_response(
    m1, m2, k1, k2,
    u10, u20, v10, v20, t
):
    """
    Menghitung perpindahan kedua massa terhadap waktu.
    Menggunakan solusi analitik getaran bebas tanpa redaman.
    """

    omega1, omega2, _, _ = natural_modes(
        m1, m2, k1, k2
    )

    mode1, mode2 = mode_shapes(
        m1, k1, k2, omega1, omega2
    )

    r1 = mode1[1]
    r2 = mode2[1]

    denominator = r2 - r1

    # Koefisien perpindahan awal
    A1 = (u10 * r2 - u20) / denominator
    A2 = (u20 - u10 * r1) / denominator

    # Koefisien kecepatan awal
    B1 = (v10 * r2 - v20) / (denominator * omega1)
    B2 = (v20 - v10 * r1) / (denominator * omega2)

    # Respons modal
    q1 = (
        A1 * np.cos(omega1 * t)
        + B1 * np.sin(omega1 * t)
    )

    q2 = (
        A2 * np.cos(omega2 * t)
        + B2 * np.sin(omega2 * t)
    )

    # Perpindahan masing-masing massa
    u1 = q1 + q2
    u2 = r1 * q1 + r2 * q2

    return u1, u2


def inverse_spring_constants(m1, m2, f1, f2):
    """
    Menghitung kemungkinan k1 dan k2
    berdasarkan dua frekuensi alami.
    """

    if m1 <= 0 or m2 <= 0:
        return []

    if f1 <= 0 or f2 <= f1:
        return []

    lambda1 = (2 * np.pi * f1)**2
    lambda2 = (2 * np.pi * f2)**2

    P = m1 * m2 * lambda1 * lambda2

    S = m1 * m2 * (lambda1 + lambda2)

    D = S**2 - 4 * (m1 + m2) * m2 * P

    tolerance = 1e-10 * max(S**2, 1.0)

    if D < -tolerance:
        return []

    D = max(D, 0.0)

    k2_values = [
        (S - np.sqrt(D)) / (2 * (m1 + m2)),
        (S + np.sqrt(D)) / (2 * (m1 + m2))
    ]

    solutions = []

    for k2 in k2_values:

        if k2 > 0:

            k1 = P / k2

            if not any(
                np.isclose(k1, s[0]) and np.isclose(k2, s[1])
                for s in solutions
            ):
                solutions.append((k1, k2))

    return solutions


# ==================================================
# B. DEKLARASI FUNGSI VISUALISASI
# ==================================================

def spring_points(x, y_start, y_end, coils=8):
    """
    Membuat koordinat zigzag untuk menggambar pegas.
    """

    if y_end <= y_start:
        return [x, x], [y_start, y_end]

    y = np.linspace(
        y_start, y_end, coils * 2 + 2
    )

    x_values = []

    for i in range(len(y)):

        if i == 0 or i == len(y) - 1:
            x_values.append(x)

        elif i % 2 == 1:
            x_values.append(x + 0.12)

        else:
            x_values.append(x - 0.12)

    return x_values, y


def draw_system(u1, u2):
    """
    Menggambar sistem dua massa dan dua pegas.
    """

    # Skala visual agar perpindahan tetap proporsional
    max_displacement = max(
        abs(u1), abs(u2), 0.001
    )

    scale = min(0.45 / max_displacement, 100)

    y1 = 2.7 + u1 * scale
    y2 = 6.4 + u2 * scale

    fig = go.Figure()

    # Penyangga atas
    fig.add_trace(go.Scatter(
        x=[0.5, 2.5],
        y=[0.5, 0.5],
        mode="lines",
        line=dict(color="black", width=8),
        showlegend=False
    ))

    # Pegas pertama
    xs, ys = spring_points(
        1.5, 0.7, y1 - 0.35
    )

    fig.add_trace(go.Scatter(
        x=xs, y=ys,
        mode="lines",
        line=dict(color="#2877B9", width=4),
        name="Pegas k1"
    ))

    # Pegas kedua
    xs, ys = spring_points(
        1.5, y1 + 0.35, y2 - 0.35
    )

    fig.add_trace(go.Scatter(
        x=xs, y=ys,
        mode="lines",
        line=dict(color="#2877B9", width=4),
        name="Pegas k2"
    ))

    # Massa pertama
    fig.add_shape(
        type="rect",
        x0=0.95, x1=2.05,
        y0=y1 - 0.35,
        y1=y1 + 0.35,
        fillcolor="#2877B9",
        line=dict(color="#164B78", width=2)
    )

    # Massa kedua
    fig.add_shape(
        type="rect",
        x0=0.95, x1=2.05,
        y0=y2 - 0.35,
        y1=y2 + 0.35,
        fillcolor="#2877B9",
        line=dict(color="#164B78", width=2)
    )

    # Label massa
    fig.add_annotation(
        x=1.5, y=y1,
        text="m1",
        font=dict(color="white", size=17),
        showarrow=False
    )

    fig.add_annotation(
        x=1.5, y=y2,
        text="m2",
        font=dict(color="white", size=17),
        showarrow=False
    )

    # Label konstanta pegas
    fig.add_annotation(
        x=1.9, y=(0.7 + y1 - 0.35) / 2,
        text="k1",
        showarrow=False
    )

    fig.add_annotation(
        x=1.9, y=(y1 + y2) / 2,
        text="k2",
        showarrow=False
    )

    # Label perpindahan
    fig.add_annotation(
        x=0.65, y=y1,
        text=f"u1 = {u1:.4f} m",
        showarrow=False
    )

    fig.add_annotation(
        x=0.65, y=y2,
        text=f"u2 = {u2:.4f} m",
        showarrow=False
    )

    fig.update_layout(
        height=550,
        title="Two-Mass Spring System",
        showlegend=False,
        xaxis=dict(
            visible=False,
            range=[0, 3]
        ),
        yaxis=dict(
            visible=False,
            range=[9, 0]
        ),
        margin=dict(l=10, r=10, t=50, b=10)
    )

    return fig


def draw_response(times, u1_values, u2_values):
    """
    Membuat grafik perpindahan kedua massa terhadap waktu.
    """

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=times,
        y=u1_values,
        mode="lines",
        name="Massa 1",
        line=dict(color="#2877B9", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=times,
        y=u2_values,
        mode="lines",
        name="Massa 2",
        line=dict(color="#E69B32", width=2)
    ))

    fig.update_layout(
        title="Displacement vs Time",
        xaxis_title="Time (s)",
        yaxis_title="Displacement (m)",
        height=400,
        hovermode="x unified"
    )

    return fig


# ==================================================
# C. PROGRAM UTAMA
# ==================================================

def main():

    st.set_page_config(
        page_title="Mass-Spring System Solver",
        page_icon="⚙️",
        layout="wide"
    )

    st.title("Two-DOF Mass-Spring System Solver")

    st.caption(
        "Interactive mechanical vibration analysis"
    )

    st.markdown("---")

    # ----------------------------------------------
    # INPUT PARAMETER
    # ----------------------------------------------

    st.sidebar.header("System Parameters")

    mode = st.sidebar.radio(
        "Analysis Mode",
        ["Forward Analysis", "Inverse Analysis"]
    )

    st.sidebar.subheader("Mass Parameters")

    m1 = st.sidebar.number_input(
        "Mass m1 (kg)",
        min_value=0.001,
        value=1.0,
        step=0.1
    )

    m2 = st.sidebar.number_input(
        "Mass m2 (kg)",
        min_value=0.001,
        value=1.0,
        step=0.1
    )

    if mode == "Forward Analysis":

        st.sidebar.subheader("Spring Parameters")

        k1 = st.sidebar.number_input(
            "Spring Constant k1 (N/m)",
            min_value=0.001,
            value=100.0,
            step=10.0
        )

        k2 = st.sidebar.number_input(
            "Spring Constant k2 (N/m)",
            min_value=0.001,
            value=100.0,
            step=10.0
        )

    else:

        st.sidebar.subheader("Measured Frequencies")

        f1_input = st.sidebar.number_input(
            "Natural Frequency f1 (Hz)",
            min_value=0.001,
            value=0.984,
            step=0.1
        )

        f2_input = st.sidebar.number_input(
            "Natural Frequency f2 (Hz)",
            min_value=0.002,
            value=2.575,
            step=0.1
        )

        solutions = inverse_spring_constants(
            m1, m2, f1_input, f2_input
        )

        if not solutions:

            st.error(
                "Tidak ditemukan solusi konstanta pegas "
                "positif untuk parameter tersebut."
            )

            st.stop()

        selected = st.sidebar.selectbox(
            "Select mathematical solution",
            range(len(solutions)),
            format_func=lambda i: (
                f"Solution {i+1}: "
                f"k1={solutions[i][0]:.3f}, "
                f"k2={solutions[i][1]:.3f}"
            )
        )

        k1, k2 = solutions[selected]

    # ----------------------------------------------
    # KONDISI AWAL
    # ----------------------------------------------

    st.sidebar.markdown("---")
    st.sidebar.subheader("Initial Conditions")

    u10 = st.sidebar.number_input(
        "Initial displacement u1 (m)",
        value=0.05,
        step=0.01,
        format="%.4f"
    )

    u20 = st.sidebar.number_input(
        "Initial displacement u2 (m)",
        value=0.0,
        step=0.01,
        format="%.4f"
    )

    v10 = st.sidebar.number_input(
        "Initial velocity v1 (m/s)",
        value=0.0,
        step=0.01,
        format="%.4f"
    )

    v20 = st.sidebar.number_input(
        "Initial velocity v2 (m/s)",
        value=0.0,
        step=0.01,
        format="%.4f"
    )

    # ----------------------------------------------
    # PERHITUNGAN SISTEM
    # ----------------------------------------------

    omega1, omega2, f1, f2 = natural_modes(
        m1, m2, k1, k2
    )

    mode1, mode2 = mode_shapes(
        m1, k1, k2, omega1, omega2
    )

    st.markdown("## 1. System Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Natural Frequency 1",
        f"{f1:.4f} Hz"
    )

    col2.metric(
        "Natural Frequency 2",
        f"{f2:.4f} Hz"
    )

    col3.metric(
        "Angular Frequency 1",
        f"{omega1:.4f} rad/s"
    )

    col4.metric(
        "Angular Frequency 2",
        f"{omega2:.4f} rad/s"
    )

    st.markdown("### Spring Constants")

    col1, col2 = st.columns(2)

    col1.metric("k1", f"{k1:.4f} N/m")
    col2.metric("k2", f"{k2:.4f} N/m")

    # ----------------------------------------------
    # PERSAMAAN MATEMATIS
    # ----------------------------------------------

    st.markdown("## 2. Mathematical Model")

    st.latex(
        r"""
        \begin{bmatrix}
        m_1&0\\
        0&m_2
        \end{bmatrix}
        \begin{bmatrix}
        \ddot{u}_1\\
        \ddot{u}_2
        \end{bmatrix}
        +
        \begin{bmatrix}
        k_1+k_2&-k_2\\
        -k_2&k_2
        \end{bmatrix}
        \begin{bmatrix}
        u_1\\
        u_2
        \end{bmatrix}
        =0
        """
    )

    # ----------------------------------------------
    # MODE SHAPES
    # ----------------------------------------------

    st.markdown("### Mode Shapes")

    mode_col1, mode_col2 = st.columns(2)

    mode_col1.write("First Mode")
    mode_col1.write(
        f"[1, {mode1[1]:.5f}]"
    )

    mode_col2.write("Second Mode")
    mode_col2.write(
        f"[1, {mode2[1]:.5f}]"
    )

    # ----------------------------------------------
    # SIMULASI PERPINDAHAN
    # ----------------------------------------------

    st.markdown("## 3. Motion Simulation")

    simulation_time = st.slider(
        "Simulation Time (seconds)",
        min_value=0.0,
        max_value=10.0,
        value=0.0,
        step=0.05
    )

    u1, u2 = displacement_response(
        m1, m2, k1, k2,
        u10, u20, v10, v20,
        simulation_time
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Displacement u1",
        f"{u1:.5f} m"
    )

    col2.metric(
        "Displacement u2",
        f"{u2:.5f} m"
    )

    st.plotly_chart(
        draw_system(u1, u2),
        use_container_width=True
    )

    # ----------------------------------------------
    # GRAFIK RESPONS GETARAN
    # ----------------------------------------------

    st.markdown("## 4. Displacement Response")

    times = np.linspace(0, 10, 501)

    u1_values = []
    u2_values = []

    for t in times:

        u1_temp, u2_temp = displacement_response(
            m1, m2, k1, k2,
            u10, u20, v10, v20, t
        )

        u1_values.append(u1_temp)
        u2_values.append(u2_temp)

    st.plotly_chart(
        draw_response(
            times,
            u1_values,
            u2_values
        ),
        use_container_width=True
    )

    # ----------------------------------------------
    # TABEL DATA HASIL
    # ----------------------------------------------

    st.markdown("## 5. Numerical Data")

    data = {
        "Time (s)": times,
        "u1 (m)": u1_values,
        "u2 (m)": u2_values
    }

    st.dataframe(
        data,
        use_container_width=True
    )

    # ----------------------------------------------
    # FOOTER
    # ----------------------------------------------

    st.markdown("---")

    st.caption(
        "Two-DOF Mass-Spring System Solver | "
        "Undamped Free Vibration Model"
    )


# ==================================================
# D. PEMANGGILAN PROGRAM UTAMA
# ==================================================

if __name__ == "__main__":
    main()
