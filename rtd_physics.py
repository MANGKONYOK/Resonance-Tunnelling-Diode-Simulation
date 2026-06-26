"""
rtd_physics.py
==============

Physics engine for an *asymmetric* double-barrier Resonant Tunnelling Diode
(RTD), solved with the Transfer-Matrix Method exactly as derived in the
TCP-IP Winter School 2025 slides ("Resonant Tunnelling Diode", group 1).

The structure is a 5-region, staircase potential:

        V=0 │ V1 │ V2 │ V3 │ V4
    ────────┤████│    │██  │       ← E (incident electron)
   region:  1    2    3    4    5
   x  <  a │ a–b │ b–c │ c–d │  > d

   * Region 1 : incident lead              V = 0
   * Region 2 : barrier 1 (height V1)      a < x < b
   * Region 3 : quantum well   (V2)        b < x < c
   * Region 4 : barrier 2 (height V3)      c < x < d
   * Region 5 : output lead    (V4)        x > d

Because V1, V3 (barrier heights) and the two widths may differ, and V2, V4
are pulled down by the applied bias, the profile is an *asymmetric* /
"staircase" wall, which is what a real biased RTD looks like.

Slide equations implemented here
--------------------------------
TISE        :  E ψ = -ħ²/2m ψ'' + V ψ
Wavefns     :  ψ₁ = A e^{ik₁x}+B e^{-ik₁x}  …  ψ₅ = J e^{ik₅x}
Wavenumbers :  kₙ = √(2m(E - Vₙ)) / ħ
Interface   :  D(kL,x)·[cL] = D(kR,x)·[cR]
               D(k,x) = [[e^{ikx},  e^{-ikx}],
                         [k e^{ikx}, -k e^{-ikx}]]
Transfer    :  [A,B]ᵀ = Ma·Mb·Mc·Md · [J,0]ᵀ  = M·[J,0]ᵀ
Amplitudes  :  J = 1/M₁₁ ,  reflection r = M₂₁/M₁₁
Transmit.   :  T = (k₅/k₁)·|J/A|² = (k₅/k₁)·1/|M₁₁|²

Only NumPy + SciPy are required for the physics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import constants

# --- Physical constants (SI), taken from scipy.constants for accuracy ---
HBAR = constants.hbar          # reduced Planck constant, J·s
M_E = constants.m_e            # free electron mass, kg
EV = constants.e               # 1 eV expressed in Joules

# GaAs conduction-band effective mass (slide reference: GaAs/AlGaAs system).
M_EFF_GAAS = 0.067


# --------------------------------------------------------------------------- #
#  Core building blocks
# --------------------------------------------------------------------------- #
def wavenumber(E_J: float, V_J: float, m: float) -> complex:
    """Complex wavenumber kₙ = √(2m(E - V)) / ħ.

    Returned complex so that classically-forbidden regions (E < V) give a
    purely imaginary k -> evanescent (decaying) wave, exactly the "wave
    shrinking inside the barrier" behaviour shown in the slides.
    """
    k = np.sqrt(2.0 * m * (E_J - V_J + 0j)) / HBAR
    # Guard the (rare) exact resonance E == V which makes the interface
    # matrix singular; nudge by a negligible amount.
    if k == 0:
        k = 1e-20 + 0j
    return k


def _interface(k: complex, x: float) -> np.ndarray:
    """Boundary-matching matrix D(k, x) for continuity of ψ and ψ'."""
    e_plus = np.exp(1j * k * x)
    e_minus = np.exp(-1j * k * x)
    return np.array(
        [[e_plus, e_minus],
         [k * e_plus, -k * e_minus]],
        dtype=complex,
    )


# --------------------------------------------------------------------------- #
#  Result container
# --------------------------------------------------------------------------- #
@dataclass
class RTDResult:
    """Everything needed to report results and plot the wavefunction."""

    # transmission / reflection
    T: float
    R: float

    # boundaries (m)
    a: float
    b: float
    c: float
    d: float

    # region potentials (J): region 1 is always 0
    V: tuple  # (V1, V2, V3, V4)

    # wavenumbers (1/m)
    k: tuple  # (k1, k2, k3, k4, k5)

    # complex amplitudes following slide notation
    A: complex
    B: complex
    C: complex
    D: complex
    F: complex
    G: complex
    H: complex
    I: complex
    J: complex

    M11: complex
    m_eff: float

    @property
    def RT_sum(self) -> float:
        return self.R + self.T

    def wavefunction(self, x: np.ndarray) -> np.ndarray:
        """Evaluate ψ(x) over the whole domain, region by region."""
        a, b, c, d = self.a, self.b, self.c, self.d
        k1, k2, k3, k4, k5 = self.k
        psi = np.zeros_like(x, dtype=complex)

        m1 = x < a
        m2 = (x >= a) & (x < b)
        m3 = (x >= b) & (x < c)
        m4 = (x >= c) & (x < d)
        m5 = x >= d

        psi[m1] = self.A * np.exp(1j * k1 * x[m1]) + self.B * np.exp(-1j * k1 * x[m1])
        psi[m2] = self.C * np.exp(1j * k2 * x[m2]) + self.D * np.exp(-1j * k2 * x[m2])
        psi[m3] = self.F * np.exp(1j * k3 * x[m3]) + self.G * np.exp(-1j * k3 * x[m3])
        psi[m4] = self.H * np.exp(1j * k4 * x[m4]) + self.I * np.exp(-1j * k4 * x[m4])
        psi[m5] = self.J * np.exp(1j * k5 * x[m5])
        return psi

    def potential_profile(self, x: np.ndarray) -> np.ndarray:
        """Potential V(x) in eV for plotting (region 1 = 0)."""
        a, b, c, d = self.a, self.b, self.c, self.d
        V1, V2, V3, V4 = (v / EV for v in self.V)
        V = np.zeros_like(x, dtype=float)
        V[(x >= a) & (x < b)] = V1
        V[(x >= b) & (x < c)] = V2
        V[(x >= c) & (x < d)] = V3
        V[x >= d] = V4
        return V


# --------------------------------------------------------------------------- #
#  Solver
# --------------------------------------------------------------------------- #
def solve_rtd(
    E_eV: float,
    V_eV: tuple = (0.30, -0.05, 0.25, -0.10),
    widths_nm: tuple = (2.0, 5.0, 3.0),
    m_eff: float = M_EFF_GAAS,
) -> RTDResult:
    """Solve the 5-region asymmetric double barrier for a single energy.

    Parameters
    ----------
    E_eV      : incident electron energy E (eV)
    V_eV      : (V1, V2, V3, V4) potentials of regions 2-5 (eV).
                V1, V3 are the two barrier heights; V2 the well; V4 the
                output lead (typically lowered by the applied bias).
    widths_nm : (L1, Delta, L2) = barrier-1 width, well width, barrier-2 width (nm)
    m_eff     : effective-mass factor (× free electron mass). 0.067 for GaAs.
    """
    m = m_eff * M_E
    E = E_eV * EV
    V1, V2, V3, V4 = (v * EV for v in V_eV)
    L1, Lw, L2 = (w * 1e-9 for w in widths_nm)

    # region boundaries (m)
    a = 0.0
    b = a + L1
    c = b + Lw
    d = c + L2

    # wavenumbers per region (region 1 sees V = 0)
    k1 = wavenumber(E, 0.0, m)
    k2 = wavenumber(E, V1, m)
    k3 = wavenumber(E, V2, m)
    k4 = wavenumber(E, V3, m)
    k5 = wavenumber(E, V4, m)

    # transfer matrices M = D(kL,x)^{-1} D(kR,x) at each interface
    Ma = np.linalg.solve(_interface(k1, a), _interface(k2, a))
    Mb = np.linalg.solve(_interface(k2, b), _interface(k3, b))
    Mc = np.linalg.solve(_interface(k3, c), _interface(k4, c))
    Md = np.linalg.solve(_interface(k4, d), _interface(k5, d))
    M = Ma @ Mb @ Mc @ Md
    M11 = M[0, 0]

    # incident amplitude A = 1  ->  J = 1/M11, reflected B = M21/M11
    A = 1.0 + 0j
    J = 1.0 / M11
    B = M[1, 0] * J

    # back-substitute to recover every region's coefficients
    HI = Md @ np.array([J, 0.0], dtype=complex)   # [H, I]
    FG = Mc @ HI                                   # [F, G]
    CD = Mb @ FG                                   # [C, D]
    C, D = CD
    F, G = FG
    H, I = HI

    # flux transmission / reflection
    k1r, k5r = k1.real, k5.real
    R = float(abs(B) ** 2)
    T = float((k5r / k1r) * abs(J) ** 2) if (k1r > 0 and k5r > 0) else 0.0

    return RTDResult(
        T=T, R=R,
        a=a, b=b, c=c, d=d,
        V=(V1, V2, V3, V4),
        k=(k1, k2, k3, k4, k5),
        A=A, B=B, C=C, D=D, F=F, G=G, H=H, I=I, J=J,
        M11=M11, m_eff=m_eff,
    )


def transmission_spectrum(
    E_grid_eV: np.ndarray,
    V_eV: tuple = (0.30, -0.05, 0.25, -0.10),
    widths_nm: tuple = (2.0, 5.0, 3.0),
    m_eff: float = M_EFF_GAAS,
) -> np.ndarray:
    """Vector of T(E) over an energy grid — the RTD resonance spectrum."""
    return np.array(
        [solve_rtd(E, V_eV, widths_nm, m_eff).T for E in E_grid_eV],
        dtype=float,
    )


# --------------------------------------------------------------------------- #
#  Self-test:  python rtd_physics.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    print("Self-test: probability conservation R + T = 1")
    for E in (0.05, 0.10, 0.20, 0.40):
        # use a symmetric, unbiased structure where R+T must equal 1 exactly
        res = solve_rtd(E, V_eV=(0.30, 0.0, 0.30, 0.0), widths_nm=(3, 5, 3))
        print(f"  E={E:5.2f} eV   T={res.T:.6f}   R={res.R:.6f}   R+T={res.RT_sum:.6f}")

    # find the first few resonances of that symmetric well
    Egrid = np.linspace(0.001, 0.35, 4000)
    Ts = transmission_spectrum(Egrid, V_eV=(0.30, 0.0, 0.30, 0.0), widths_nm=(3, 5, 3))
    from scipy.signal import find_peaks
    pk, _ = find_peaks(Ts, height=0.2)
    print("Resonant energies (T peaks):", np.round(Egrid[pk], 4), "eV")
