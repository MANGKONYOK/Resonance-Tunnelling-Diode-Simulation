# Resonance-Tunnelling-Diode-Simulation

Interactive simulation of an **asymmetric double-barrier Resonant Tunnelling
Diode (RTD)**, built for the TCP-IP Winter School 2025 project (group 1).

Fire an electron of energy `E` at a 5-region *staircase* potential and watch:

- the wavefunction `|ψ(x)|²` **shrink** (decay) inside each barrier, and
- the transmission `T` spike toward **1** when `E` matches a quantised level
  `E₁, E₂, …` of the quantum well — **resonant tunnelling**.

![system](https://img.shields.io/badge/regions-5-blue) ![method](https://img.shields.io/badge/method-transfer%20matrix-purple)

## The model

A 5-region staircase (asymmetric because the two barrier heights/widths differ
and the bias pulls the downstream regions down):

```
        V=0 │ V1 │ V2 │ V3 │ V4
   region:  1    2    3    4    5
   x  <  a │ a–b │ b–c │ c–d │  > d
```

| Region | Potential | Wavefunction |
|---|---|---|
| 1 incident lead | `0`  | `ψ₁ = A e^{ik₁x} + B e^{-ik₁x}` |
| 2 barrier 1     | `V₁` | `ψ₂ = C e^{ik₂x} + D e^{-ik₂x}` |
| 3 quantum well  | `V₂` | `ψ₃ = F e^{ik₃x} + G e^{-ik₃x}` |
| 4 barrier 2     | `V₃` | `ψ₄ = H e^{ik₄x} + I e^{-ik₄x}` |
| 5 output lead   | `V₄` | `ψ₅ = J e^{ik₅x}` |

with `kₙ = √(2m(E − Vₙ)) / ħ`. Continuity of `ψ` and `ψ′` at `a, b, c, d`
gives four transfer matrices; the device matrix is

```
[A, B]ᵀ = Ma · Mb · Mc · Md · [J, 0]ᵀ = M · [J, 0]ᵀ
T = (k₅/k₁) · 1 / |M₁₁|²
```

### Typical GaAs/AlGaAs values (slide parameter table)

| Parameter | Value |
|---|---|
| Well width Δ | 5 nm |
| Barrier thickness L | 2–3 nm |
| Barrier height V | 0.25–0.35 eV |
| Peak bias voltage | 0.1–0.5 V |
| Effective mass m\* | 0.067 mₑ |

Reference: [Mazumder RTD model](http://web.eecs.umich.edu/~mazum/PAPERS-MAZUM/RTD-Model.pdf).

## Files

| File | Purpose |
|---|---|
| `rtd_physics.py` | Transfer-matrix physics engine (NumPy + SciPy). Run directly for a self-test. |
| `app.py` | Streamlit UI: wavefunction view + `T(E)` resonance spectrum. |
| `requirements.txt` | Dependencies. |
| `.streamlit/config.toml` | Theme. |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Quick physics sanity check (prints `R + T = 1.000000` and the resonant
energies, no UI needed):

```bash
python rtd_physics.py
```

## Host it (Streamlit Community Cloud — free)

1. Push this repo to GitHub.
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. **New app** → pick this repo, branch `main`, main file `app.py`.
4. Deploy. `requirements.txt` is installed automatically and you get a public
   `*.streamlit.app` URL.

## Tips

- Open the **Resonance spectrum T(E)** tab to read off `E₁, E₂, …`, then set
  the energy slider to a peak to see `T → 1` and a large standing wave.
- Make it asymmetric: give `V₁ ≠ V₃` or `L₁ ≠ L₂`, or raise the **bias tilt**.
- `m*/mₑ = 0.067` is GaAs; set `1.0` for a textbook free electron.