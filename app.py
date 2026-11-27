
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import json
import math

# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="Two-DOF Mass-Spring Simulator",
    page_icon="⚙️",
    layout="wide"
)

st.title("Two-DOF Mass-Spring System Solver")
st.caption(
    "Interactive Mechanical Vibration Analysis | "
    "Undamped Free Vibration"
)

# ============================================================
# 2. FUNGSI PERHITUNGAN
# ============================================================

def natural_modes(m1, m2, k1, k2):
    """
    Menghitung frekuensi alami sistem dua derajat kebebasan.
    """

    A = m1 * m2
    B = m2 * k1 + (m1 + m2) * k2
    C = k1 * k2

    D = B**2 - 4 * A * C

    if D < 0:
        raise ValueError("Diskriminan negatif.")

    lam1 = (B - math.sqrt(D)) / (2 * A)
    lam2 = (B + math.sqrt(D)) / (2 * A)

    if lam1 <= 0 or lam2 <= 0:
        raise ValueError("Nilai eigen tidak valid.")

    w1 = math.sqrt(lam1)
    w2 = math.sqrt(lam2)

    f1 = w1 / (2 * math.pi)
    f2 = w2 / (2 * math.pi)

    return w1, w2, f1, f2


def mode_shapes(m1, k1, k2, w1, w2):
    """
    Menghitung bentuk mode getaran.
    """

    r1 = (k1 + k2 - m1 * w1**2) / k2
    r2 = (k1 + k2 - m1 * w2**2) / k2

    return [1.0, r1], [1.0, r2]


def inverse_spring_constants(m1, m2, f1, f2):
    """
    Menghitung kemungkinan konstanta pegas
    berdasarkan dua frekuensi alami.
    """

    if min(m1, m2, f1, f2) <= 0 or f1 >= f2:
        return []

    l1 = (2 * math.pi * f1)**2
    l2 = (2 * math.pi * f2)**2

    P = m1 * m2 * l1 * l2
    S = m2 * (l1 + l2)

    # (m1+m2)k2² - S*k2 + P = 0
    D = S**2 - 4 * (m1 + m2) * P

    tolerance = 1e-12 * max(S**2, 1.0)

    if D < -tolerance:
        return []

    D = max(D, 0.0)

    roots = [
        (S - math.sqrt(D)) / (2 * (m1 + m2)),
        (S + math.sqrt(D)) / (2 * (m1 + m2))
    ]

    solutions = []

    for k2 in roots:
        if k2 > 0:
            k1 = P / k2
            solutions.append((k1, k2))

    return solutions


# ============================================================
# 3. INPUT PARAMETER
# ============================================================

st.sidebar.title("Simulation Parameters")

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

solutions = []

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
        "Frequency f1 (Hz)",
        min_value=0.001,
        value=0.984,
        step=0.1
    )

    f2_input = st.sidebar.number_input(
        "Frequency f2 (Hz)",
        min_value=0.002,
        value=2.575,
        step=0.1
    )

    solutions = inverse_spring_constants(
        m1, m2, f1_input, f2_input
    )

    if not solutions:
        st.error(
            "Tidak ditemukan pasangan konstanta pegas positif. "
            "Periksa kembali massa dan frekuensi."
        )
        st.stop()

    selected = st.sidebar.selectbox(
        "Select Solution",
        range(len(solutions)),
        format_func=lambda i: (
            f"Solution {i+1} | "
            f"k1={solutions[i][0]:.3f}, "
            f"k2={solutions[i][1]:.3f}"
        )
    )

    k1, k2 = solutions[selected]

# ============================================================
# 4. KONDISI AWAL
# ============================================================

st.sidebar.divider()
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

# ============================================================
# 5. PERHITUNGAN HASIL
# ============================================================

w1, w2, f1, f2 = natural_modes(
    m1, m2, k1, k2
)

mode1, mode2 = mode_shapes(
    m1, k1, k2, w1, w2
)

st.divider()
st.header("1. Numerical Results")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Frequency 1", f"{f1:.4f} Hz")
c2.metric("Frequency 2", f"{f2:.4f} Hz")
c3.metric("Omega 1", f"{w1:.4f} rad/s")
c4.metric("Omega 2", f"{w2:.4f} rad/s")

c1, c2 = st.columns(2)

c1.metric("Spring Constant k1", f"{k1:.4f} N/m")
c2.metric("Spring Constant k2", f"{k2:.4f} N/m")

st.subheader("2. Mode Shapes")

c1, c2 = st.columns(2)

c1.write(f"**Mode 1:** [1, {mode1[1]:.5f}]")
c2.write(f"**Mode 2:** [1, {mode2[1]:.5f}]")

# ============================================================
# 6. MODEL MATEMATIS
# ============================================================

st.subheader("3. Mathematical Model")

st.latex(
    r"""
    M\ddot{u}+Ku=0
    """
)

st.latex(
    r"""
    M=
    \begin{bmatrix}
    m_1&0\\
    0&m_2
    \end{bmatrix}
    """
)

st.latex(
    r"""
    K=
    \begin{bmatrix}
    k_1+k_2&-k_2\\
    -k_2&k_2
    \end{bmatrix}
    """
)

# ============================================================
# 7. DATA UNTUK JAVASCRIPT
# ============================================================

simulation_data = {
    "m1": m1,
    "m2": m2,
    "k1": k1,
    "k2": k2,
    "u10": u10,
    "u20": u20,
    "v10": v10,
    "v20": v20,
    "w1": w1,
    "w2": w2,
    "r1": mode1[1],
    "r2": mode2[1]
}

# ============================================================
# 8. HTML DAN JAVASCRIPT ANIMATION ENGINE
# ============================================================

html_code = r"""
<!DOCTYPE html>
<html>
<head>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 12px;
    font-family: Arial, sans-serif;
    color: #263445;
    background: transparent;
}

.panel {
    background: #ffffff;
    border: 1px solid #dce3eb;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 14px;
}

h3 {
    margin: 0 0 12px 0;
    font-size: 17px;
}

.controls {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    align-items: center;
}

button {
    border: 0;
    border-radius: 7px;
    padding: 10px 18px;
    font-weight: 600;
    cursor: pointer;
    background: #2877b9;
    color: white;
}

button.secondary {
    background: #e8edf3;
    color: #263445;
}

button:disabled {
    opacity: 0.5;
    cursor: default;
}

select {
    border: 1px solid #ccd5df;
    border-radius: 7px;
    padding: 9px;
    background: white;
}

.status {
    margin-left: auto;
    font-size: 12px;
    color: #66788a;
}

.readings {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 15px;
}

.reading {
    background: #f2f6fa;
    border-radius: 8px;
    padding: 12px;
    min-width: 0;
}

.reading small {
    display: block;
    color: #66788a;
    margin-bottom: 5px;
}

.reading strong {
    font-size: 19px;
    overflow-wrap: anywhere;
}

canvas {
    width: 100%;
    display: block;
}

#system {
    height: 390px;
}

#graph {
    height: 270px;
}

.legend {
    display: flex;
    gap: 18px;
    font-size: 12px;
    color: #66788a;
    margin-top: 8px;
}

.dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 5px;
}

@media(max-width:480px) {
    .readings {
        grid-template-columns: 1fr 1fr;
    }

    .status {
        width: 100%;
        margin-left: 0;
    }
}

</style>

</head>

<body>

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

        <select id="speed">
            <option value="0.25">0.25× Speed</option>
            <option value="0.5">0.5× Speed</option>
            <option value="1" selected>1× Speed</option>
            <option value="1.5">1.5× Speed</option>
            <option value="2">2× Speed</option>
            <option value="3">3× Speed</option>
        </select>

        <span class="status" id="status">
            ● Ready
        </span>

    </div>

    <div class="readings">

        <div class="reading">
            <small>Simulation Time</small>
            <strong id="clock">0.000 s</strong>
        </div>

        <div class="reading">
            <small>Displacement u1</small>
            <strong id="u1">0.00000 m</strong>
        </div>

        <div class="reading">
            <small>Displacement u2</small>
            <strong id="u2">0.00000 m</strong>
        </div>

    </div>

</div>


<div class="panel">

    <h3>Live Mechanical System</h3>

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
    </div>

</div>


<div class="panel">

    <h3>Live Displacement Response</h3>

    <canvas id="graph"></canvas>

    <div class="legend">
        <span>
            <i class="dot" style="background:#2877b9"></i>
            u1(t)
        </span>

        <span>
            <i class="dot" style="background:#e69b32"></i>
            u2(t)
        </span>
    </div>

</div>


<script>

const P = __PARAMS__;

const systemCanvas = document.getElementById("system");
const graphCanvas = document.getElementById("graph");

const sctx = systemCanvas.getContext("2d");
const gctx = graphCanvas.getContext("2d");

let playing = false;
let simTime = 0;
let speed = 1;
let lastFrame = null;

let history = [];
const maxHistory = 600;

const {m1,m2,k1,k2,u10,u20,v10,v20,w1,w2,r1,r2} = P;


// ==================================================
// 1. KOEFISIEN RESPONS MODAL
// ==================================================

const den = r2-r1;

const A1 = (u10*r2-u20)/den;
const A2 = (u20-u10*r1)/den;

const B1 = (v10*r2-v20)/(den*w1);
const B2 = (v20-v10*r1)/(den*w2);


// ==================================================
// 2. FUNGSI RESPONS GETARAN
// ==================================================

function response(t) {

    const q1 =
        A1*Math.cos(w1*t) +
        B1*Math.sin(w1*t);

    const q2 =
        A2*Math.cos(w2*t) +
        B2*Math.sin(w2*t);

    const u1 = q1+q2;
    const u2 = r1*q1+r2*q2;

    return {u1,u2};
}


// ==================================================
// 3. FUNGSI RESIZE CANVAS
// ==================================================

function resizeCanvas(canvas,ctx) {

    const rect = canvas.getBoundingClientRect();

    const ratio = window.devicePixelRatio || 1;

    canvas.width = rect.width*ratio;
    canvas.height = rect.height*ratio;

    ctx.setTransform(ratio,0,0,ratio,0,0);

    return {
        width: rect.width,
        height: rect.height
    };
}


// ==================================================
// 4. FUNGSI MENGGAMBAR PEGAS
// ==================================================

function drawSpring(ctx,x,y1,y2,amplitude=9,coils=9) {

    ctx.beginPath();
    ctx.moveTo(x,y1);

    const length = y2-y1;

    for(let i=1;i<=coils*2;i++) {

        const y = y1+length*i/(coils*2+1);

        const offset = i%2===1 ? amplitude : -amplitude;

        ctx.lineTo(x+offset,y);
    }

    ctx.lineTo(x,y2);

    ctx.stroke();

}


// ==================================================
// 5. FUNGSI MENGGAMBAR SISTEM MASSA-PEGAS
// ==================================================

function drawSystem(u1,u2) {

    const {width,height} = resizeCanvas(
        systemCanvas,sctx
    );

    const ctx = sctx;

    ctx.clearRect(0,0,width,height);

    const center = width/2;

    const massWidth = Math.min(110,width*0.36);
    const massHeight = 43;

    const top = 40;

    const equilibrium1 = height*0.34;
    const equilibrium2 = height*0.70;

    const visualScale = Math.min(
        height*0.13/
        Math.max(Math.abs(u1),Math.abs(u2),0.01),
        250
    );

    const y1 = equilibrium1-u1*visualScale;
    const y2 = equilibrium2-u2*visualScale;

    // Penyangga
    ctx.fillStyle = "#536579";
    ctx.fillRect(center-100,top,200,7);

    for(let i=0;i<10;i++) {

        ctx.beginPath();
        ctx.moveTo(center-100+i*22,top);
        ctx.lineTo(center-107+i*22,top+12);
        ctx.strokeStyle = "#a0acb9";
        ctx.lineWidth = 2;
        ctx.stroke();
    }

    // Pegas pertama
    ctx.strokeStyle = "#2877b9";
    ctx.lineWidth = 3;

    drawSpring(
        ctx,
        center,
        top+7,
        y1-massHeight/2
    );

    // Pegas kedua
    drawSpring(
        ctx,
        center,
        y1+massHeight/2,
        y2-massHeight/2
    );

    // Massa 1
    ctx.fillStyle = "#2877b9";
    ctx.fillRect(
        center-massWidth/2,
        y1-massHeight/2,
        massWidth,
        massHeight
    );

    // Massa 2
    ctx.fillStyle = "#e69b32";
    ctx.fillRect(
        center-massWidth/2,
        y2-massHeight/2,
        massWidth,
        massHeight
    );

    // Label massa
    ctx.font = "bold 15px Arial";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.fillStyle = "white";
    ctx.fillText("m₁",center,y1);
    ctx.fillText("m₂",center,y2);

    // Label konstanta pegas
    ctx.font = "13px Arial";
    ctx.fillStyle = "#526477";

    ctx.fillText(
        "k₁ = "+k1.toFixed(1)+" N/m",
        center+68,
        (top+y1)/2
    );

    ctx.fillText(
        "k₂ = "+k2.toFixed(1)+" N/m",
        center+68,
        (y1+y2)/2
    );

    // Garis kesetimbangan
    ctx.setLineDash([4,5]);
    ctx.strokeStyle = "#b7c3cf";
    ctx.lineWidth = 1;

    ctx.beginPath();
    ctx.moveTo(center-massWidth/2-15,equilibrium1);
    ctx.lineTo(center+massWidth/2+15,equilibrium1);

    ctx.moveTo(center-massWidth/2-15,equilibrium2);
    ctx.lineTo(center+massWidth/2+15,equilibrium2);

    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = "11px Arial";
    ctx.fillStyle = "#77889a";
    ctx.textAlign = "left";

    ctx.fillText("Equilibrium",8,equilibrium1-7);
    ctx.fillText("Equilibrium",8,equilibrium2-7);

}


// ==================================================
// 6. FUNGSI MENGGAMBAR GRAFIK REALTIME
// ==================================================

function drawGraph() {

    const {width,height} = resizeCanvas(
        graphCanvas,gctx
    );

    const ctx = gctx;

    ctx.clearRect(0,0,width,height);

    const left = 48;
    const right = width-12;
    const top = 18;
    const bottom = height-30;

    const graphWidth = right-left;
    const graphHeight = bottom-top;

    const visibleTime = 8;

    const recent = history.filter(
        p => p.t >= Math.max(0,simTime-visibleTime)
    );

    let maxValue = 0.01;

    recent.forEach(p => {
        maxValue = Math.max(
            maxValue,
            Math.abs(p.u1),
            Math.abs(p.u2)
        );
    });

    maxValue *= 1.2;

    // Grid
    ctx.strokeStyle = "#e2e8ef";
    ctx.lineWidth = 1;

    for(let i=0;i<=4;i++) {

        const y = top+graphHeight*i/4;

        ctx.beginPath();
        ctx.moveTo(left,y);
        ctx.lineTo(right,y);
        ctx.stroke();
    }

    // Sumbu nol
    const zeroY = top+graphHeight/2;

    ctx.strokeStyle = "#8797a7";

    ctx.beginPath();
    ctx.moveTo(left,zeroY);
    ctx.lineTo(right,zeroY);
    ctx.stroke();

    // Label sumbu
    ctx.fillStyle = "#657589";
    ctx.font = "11px Arial";

    ctx.textAlign = "center";
    ctx.fillText(
        "Time (s)",
        (left+right)/2,
        height-5
    );

    ctx.textAlign = "right";
    ctx.fillText(
        "+"+maxValue.toFixed(3),
        left-6,
        top+5
    );

    ctx.fillText(
        "0",
        left-6,
        zeroY+4
    );

    ctx.fillText(
        "-"+maxValue.toFixed(3),
        left-6,
        bottom
    );

    if(recent.length<2) return;

    const startTime = Math.max(
        0,simTime-visibleTime
    );

    const endTime = Math.max(
        startTime+0.001,simTime
    );

    function plot(key,color) {

        ctx.beginPath();

        recent.forEach((point,index)=>{

            const x = left+
                (point.t-startTime)/
                (endTime-startTime)*graphWidth;

            const y = zeroY-
                point[key]/maxValue*graphHeight/2;

            if(index===0) {
                ctx.moveTo(x,y);
            } else {
                ctx.lineTo(x,y);
            }

        });

        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.stroke();

    }

    plot("u1","#2877b9");
    plot("u2","#e69b32");

}


// ==================================================
// 7. UPDATE HASIL NUMERIK
// ==================================================

function updateReadings(u1,u2) {

    document.getElementById("clock").textContent =
        simTime.toFixed(3)+" s";

    document.getElementById("u1").textContent =
        u1.toFixed(5)+" m";

    document.getElementById("u2").textContent =
        u2.toFixed(5)+" m";

}


// ==================================================
// 8. MESIN ANIMASI REALTIME
// ==================================================

function animate(timestamp) {

    if(!playing) return;

    if(lastFrame===null) {
        lastFrame=timestamp;
    }

    const delta = Math.min(
        (timestamp-lastFrame)/1000,
        0.05
    );

    lastFrame=timestamp;

    simTime += delta*speed;

    const result = response(simTime);

    history.push({
        t:simTime,
        u1:result.u1,
        u2:result.u2
    });

    if(history.length>maxHistory) {
        history.shift();
    }

    drawSystem(result.u1,result.u2);

    drawGraph();

    updateReadings(
        result.u1,
        result.u2
    );

    requestAnimationFrame(animate);

}


// ==================================================
// 9. TOMBOL PLAY
// ==================================================

document.getElementById("play").onclick=()=>{

    if(playing) return;

    playing=true;
    lastFrame=null;

    document.getElementById("status").textContent =
        "● Running";

    requestAnimationFrame(animate);

};


// ==================================================
// 10. TOMBOL PAUSE
// ==================================================

document.getElementById("pause").onclick=()=>{

    playing=false;
    lastFrame=null;

    document.getElementById("status").textContent =
        "● Paused";

};


// ==================================================
// 11. TOMBOL RESET
// ==================================================

document.getElementById("reset").onclick=()=>{

    playing=false;

    simTime=0;
    lastFrame=null;

    history=[];

    const result=response(0);

    history.push({
        t:0,
        u1:result.u1,
        u2:result.u2
    });

    drawSystem(result.u1,result.u2);

    drawGraph();

    updateReadings(
        result.u1,
        result.u2
    );

    document.getElementById("status").textContent =
        "● Reset";

};


// ==================================================
// 12. PENGATUR KECEPATAN
// ==================================================

document.getElementById("speed").onchange=(event)=>{

    speed=Number(event.target.value);

};


// ==================================================
// 13. INISIALISASI
// ==================================================

function initialize() {

    const result=response(0);

    history=[{
        t:0,
        u1:result.u1,
        u2:result.u2
    }];

    drawSystem(result.u1,result.u2);

    drawGraph();

    updateReadings(
        result.u1,
        result.u2
    );

}

window.addEventListener("resize",initialize);

initialize();

</script>

</body>
</html>
"""

# Mengirim parameter Python ke JavaScript
params_json = json.dumps(simulation_data)

html_code = html_code.replace(
    "__PARAMS__",
    params_json
)

# ============================================================
# 9. MENAMPILKAN ANIMASI
# ============================================================

st.divider()
st.header("4. Real-Time Motion Simulation")

st.caption(
    "Gunakan tombol Play untuk menjalankan gerakan kedua massa. "
    "Grafik akan diperbarui secara bersamaan."
)

components.html(
    html_code,
    height=1050,
    scrolling=False
)

st.caption(
    "Simulation Engine: Python + JavaScript Canvas + "
    "requestAnimationFrame"
)

# ============================================================
# 10. INFORMASI SISTEM
# ============================================================

with st.expander("Model assumptions and information"):

    st.markdown("""
    **Physical assumptions:**

    1. Sistem terdiri dari dua massa dan dua pegas.
    2. Pegas bersifat linear.
    3. Tidak terdapat redaman.
    4. Tidak terdapat gaya eksternal.
    5. Gerakan dihitung relatif terhadap posisi kesetimbangan.
    6. Kondisi awal berupa perpindahan dan kecepatan kedua massa.

    **Equations of motion:**

    M u'' + K u = 0

    **Mass matrix:**

    M = [[m1, 0], [0, m2]]

    **Stiffness matrix:**

    K = [[k1+k2, -k2], [-k2, k2]]
    """)
