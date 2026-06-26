"""
app.py — Resonant Tunnelling Diode (RTD) Simulator
==================================================

Interactive Streamlit app for the asymmetric double-barrier RTD from the
TCP-IP Winter School 2025 slides (group 1).

Physics lives in `rtd_physics.py` (Transfer-Matrix Method). This file is the
UI: shoot an electron of energy E at a 5-region staircase potential and watch

  * the wavefunction |ψ(x)|² decay (shrink) inside the barriers, and
  * the transmission T spike to ~1 when E hits a resonance E₁, E₂, … in the
    quantum well  ->  "Resonant Tunnelling".

Run locally:   streamlit run app.py
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy.signal import find_peaks

import rtd_physics as rtd

# --------------------------------------------------------------------------- #
#  Page + theme
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Resonant Tunnelling Diode Simulator",
    page_icon="🌀",
    layout="wide",
)
sns.set_theme(style="whitegrid", context="talk")
PALETTE = sns.color_palette("deep")

st.title("🌀 Resonant Tunnelling Diode — Asymmetric Double Barrier")
st.caption(
    "5-region staircase potential · Transfer-Matrix Method · "
    "TCP-IP Winter School 2025 (group 1).  GaAs/AlGaAs reference: "
    "[Mazumder RTD model](http://web.eecs.umich.edu/~mazum/PAPERS-MAZUM/RTD-Model.pdf)"
)

# --------------------------------------------------------------------------- #
#  Sidebar — parameters (slide variables)
# --------------------------------------------------------------------------- #
sb = st.sidebar
sb.header("⚛️  Parameters")

sb.markdown("**Incident electron**")
E_eV = sb.slider("Energy  E  (eV)", 0.001, 0.600, 0.040, 0.001,
                 help="Kinetic energy of the electron fired from the left lead. "
                      "0.040 eV sits on the ground resonance E₁ of the default device.")
m_eff = sb.slider("Effective mass  m*/mₑ", 0.01, 1.0, rtd.M_EFF_GAAS, 0.001,
                  help="GaAs conduction band ≈ 0.067. Set 1.0 for a free electron.")

sb.divider()
sb.markdown("**Barrier heights & widths**  *(staircase = asymmetric)*")
c1, c2 = sb.columns(2)
with c1:
    V1 = st.slider("V₁  (eV)", 0.0, 0.6, 0.30, 0.01, help="Barrier 1 height")
    V3 = st.slider("V₃  (eV)", 0.0, 0.6, 0.25, 0.01, help="Barrier 2 height (≠ V₁ → asymmetric)")
with c2:
    L1 = st.slider("L₁  (nm)", 0.5, 6.0, 2.0, 0.1, help="Barrier 1 width")
    L2 = st.slider("L₂  (nm)", 0.5, 6.0, 3.0, 0.1, help="Barrier 2 width (≠ L₁ → asymmetric)")

sb.markdown("**Quantum well & output lead**")
c3, c4 = sb.columns(2)
with c3:
    V2 = st.slider("V₂  well (eV)", -0.4, 0.4, -0.05, 0.01, help="Well floor (lowered by bias)")
    V4 = st.slider("V₄  lead (eV)", -0.4, 0.4, -0.10, 0.01, help="Output lead (lowered by bias)")
with c4:
    Delta = st.slider("Δ  well (nm)", 1.0, 12.0, 5.0, 0.1, help="Well width — sets resonances")

bias = sb.slider("Extra applied bias tilt (V)", 0.0, 0.5, 0.0, 0.01,
                 help="Linear potential drop across the device (lowers downstream "
                      "regions), the physical origin of the asymmetric staircase.")

sb.divider()
sb.markdown("**Plot options**")
plot_mode = sb.selectbox("Wavefunction curves",
                         ["|ψ(x)|²  +  Re/Im", "|ψ(x)|² only", "Re/Im ψ(x) only"])
pad_mult = sb.slider("Plot padding (× device length)", 0.5, 5.0, 1.5, 0.5)
Npts = sb.slider("Grid points", 600, 8000, 3000, 200)

# --------------------------------------------------------------------------- #
#  Build the (possibly bias-tilted) potential and solve
# --------------------------------------------------------------------------- #
# A linear bias drop adds 0, -¼V, -½V, -¾V, -V across regions 1..5.
V_eV = (V1 - 0.25 * bias,
        V2 - 0.50 * bias,
        V3 - 0.75 * bias,
        V4 - 1.00 * bias)
widths = (L1, Delta, L2)

if E_eV <= 0:
    st.error("E must be > 0."); st.stop()

res = rtd.solve_rtd(E_eV, V_eV=V_eV, widths_nm=widths, m_eff=m_eff)


@st.cache_data(show_spinner=False)
def spectrum(V_eV, widths, m_eff, e_max):
    Egrid = np.linspace(0.001, e_max, 1200)
    Ts = rtd.transmission_spectrum(Egrid, V_eV=V_eV, widths_nm=widths, m_eff=m_eff)
    return Egrid, Ts


# --------------------------------------------------------------------------- #
#  Layout
# --------------------------------------------------------------------------- #
left, right = st.columns([2, 1], gap="large")

# ---- coordinate grid (nm) ----
device_len = res.d - res.a
pad = pad_mult * device_len
x = np.linspace(res.a - pad, res.d + pad, Npts)
x_nm = x * 1e9
psi = res.wavefunction(x)
prob = np.abs(psi) ** 2
Vx = res.potential_profile(x)

with left:
    tab_psi, tab_spec = st.tabs(["🌊 Wavefunction & potential", "📈 Resonance spectrum T(E)"])

    # ---------------- Wavefunction tab ----------------
    with tab_psi:
        fig, ax = plt.subplots(figsize=(11, 6))

        # shade barriers / well, draw potential on a twin axis
        axV = ax.twinx()
        axV.plot(x_nm, Vx, color="0.35", lw=2, label="V(x)")
        axV.fill_between(x_nm, 0, Vx, where=(Vx > 0), color="0.6", alpha=0.25)
        axV.fill_between(x_nm, 0, Vx, where=(Vx < 0), color=PALETTE[0], alpha=0.10)
        axV.axhline(E_eV, color=PALETTE[3], ls="--", lw=1.5, label="E")
        axV.set_ylabel("Potential V(x), Energy E  (eV)")
        axV.grid(False)

        if plot_mode != "Re/Im ψ(x) only":
            scale = prob.max() if prob.max() > 0 else 1.0
            ax.plot(x_nm, prob / scale, color=PALETTE[2], lw=2.2, label="|ψ(x)|² (norm.)")
        if plot_mode != "|ψ(x)|² only":
            amp = np.abs(psi).max() or 1.0
            ax.plot(x_nm, psi.real / amp, color=PALETTE[0], lw=1.2, alpha=0.9, label="Re ψ")
            ax.plot(x_nm, psi.imag / amp, color=PALETTE[1], lw=1.2, alpha=0.7, label="Im ψ")

        for xb in (res.a, res.b, res.c, res.d):
            ax.axvline(xb * 1e9, color="0.7", ls=":", lw=1)
        ax.set_xlabel("x  (nm)")
        ax.set_ylabel("Normalised wavefunction")
        ax.set_title(f"Electron @ E = {E_eV:.3f} eV   →   T = {res.T:.4f}")

        # merged legend
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = axV.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=10, framealpha=0.9)
        fig.tight_layout()
        st.pyplot(fig)
        st.caption(
            "Inside a barrier (E < V) the wave is evanescent — |ψ|² **shrinks**. "
            "On resonance the well traps a large standing wave and T → 1."
        )

    # ---------------- Spectrum tab ----------------
    with tab_spec:
        e_max = max(0.6, 1.2 * E_eV, float(max(V_eV)) + 0.2)
        Egrid, Ts = spectrum(V_eV, widths, m_eff, e_max)
        peaks, _ = find_peaks(Ts, height=0.15, prominence=0.05)

        figs, axs = plt.subplots(figsize=(11, 6))
        axs.plot(Egrid, Ts, color=PALETTE[0], lw=2.2)
        axs.fill_between(Egrid, Ts, color=PALETTE[0], alpha=0.12)
        axs.axvline(E_eV, color=PALETTE[3], ls="--", lw=1.5, label=f"current E = {E_eV:.3f} eV")
        for i, p in enumerate(peaks, 1):
            axs.plot(Egrid[p], Ts[p], "o", color=PALETTE[2], ms=10)
            axs.annotate(f"E{i}\n{Egrid[p]:.3f} eV", (Egrid[p], Ts[p]),
                         textcoords="offset points", xytext=(0, 10),
                         ha="center", fontsize=10, color=PALETTE[2])
        axs.set_xlabel("Incident energy  E  (eV)")
        axs.set_ylabel("Transmission  T(E)")
        axs.set_ylim(-0.02, 1.05)
        axs.set_title("Resonant peaks = quantised levels of the well")
        axs.legend(loc="upper left", fontsize=10)
        figs.tight_layout()
        st.pyplot(figs)

        if len(peaks):
            st.success("Resonant (quantised) energies:  "
                       + ",  ".join(f"E{i} = {Egrid[p]:.3f} eV"
                                    for i, p in enumerate(peaks, 1)))
        else:
            st.info("No sharp resonance in this window — widen the well Δ or lower the barriers.")

# --------------------------------------------------------------------------- #
#  Right column — numbers
# --------------------------------------------------------------------------- #
with right:
    st.subheader("Results")
    m1, m2, m3 = st.columns(3)
    m1.metric("Transmission T", f"{res.T:.4f}")
    m2.metric("Reflection R", f"{res.R:.4f}")
    m3.metric("R + T", f"{res.RT_sum:.4f}")
    if res.T > 0.5:
        st.success("On resonance — electron tunnels through. ⚡")
    elif res.T < 0.05:
        st.warning("Off resonance — electron is reflected. 🪞")

    st.subheader("Geometry")
    st.write(
        f"Boundaries (nm):  a = {res.a*1e9:.2f},  b = {res.b*1e9:.2f},  "
        f"c = {res.c*1e9:.2f},  d = {res.d*1e9:.2f}"
    )
    st.write(f"Device length = {(res.d - res.a)*1e9:.2f} nm")

    st.subheader("Region potentials (eV)")
    st.write(
        f"V₁ = {V_eV[0]:.3f},  V₂ = {V_eV[1]:.3f},  "
        f"V₃ = {V_eV[2]:.3f},  V₄ = {V_eV[3]:.3f}"
    )

    with st.expander("Wavenumbers kₙ (1/nm)"):
        for i, ki in enumerate(res.k, 1):
            st.write(f"k{i} = {ki*1e-9:.4f}")

    with st.expander("Complex amplitudes (A…J)"):
        st.write(f"A = {res.A:.3g}   B = {res.B:.3g}")
        st.write(f"C = {res.C:.3g}   D = {res.D:.3g}")
        st.write(f"F = {res.F:.3g}   G = {res.G:.3g}")
        st.write(f"H = {res.H:.3g}   I = {res.I:.3g}")
        st.write(f"J = {res.J:.3g}")
        st.write(f"M₁₁ = {res.M11:.3g}")

    if E_eV < V_eV[0]:
        st.info("E < V₁ → evanescent (decaying) wave inside barrier 1.")
    else:
        st.info("E > V₁ → over-the-barrier oscillation.")

# --------------------------------------------------------------------------- #
#  Footer
# --------------------------------------------------------------------------- #
with st.expander("ℹ️  Slide reference & typical GaAs/AlGaAs values"):
    st.markdown(
        """
| Parameter | Typical value (GaAs/AlGaAs) |
|---|---|
| Well width Δ | 5 nm |
| Barrier thickness L | 2–3 nm |
| Barrier height V | 0.25–0.35 eV |
| Peak bias voltage | 0.1–0.5 V |
| Effective mass m* | 0.067 mₑ |

**Method:** Transfer-Matrix.  `[A,B]ᵀ = Ma·Mb·Mc·Md·[J,0]ᵀ`, then
`T = (k₅/k₁)·1/|M₁₁|²`.  To see resonances clearly, fix the barriers and
sweep E across the peaks in the *Resonance spectrum* tab.
        """
    )