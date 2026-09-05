"""
test_mcmc.py
------------
Prueba del módulo MCMC con datos sintéticos.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import eclipwind as ew
from eclipwind.utils import G, Msun, Rsun, pi

# ── 1. Generar datos sintéticos ──────────────────────────────────────────────

p = 5.2207
e = 0.0
omega = 0.0
q = 0.5
asini = 50.0
mu1 = 0.6
Teff1 = 39000
A1, A2 = 1, 1
beta1, beta2 = 0.25, 0.25
c1, d1 = -0.2604, 0.6811
c2, d2 = -0.2545, 0.6705
lmda = 8000
N1, N2 = 30, 20
l3 = 0

mu2_true = 0.4
incl_true = 80.0
Teff2_true = 60000

b_params = {
    "p": p, "e": e, "omega": omega, "incl": incl_true,
    "q": q, "asini": asini, "mu1": mu1, "mu2": mu2_true,
    "Teff1": Teff1, "Teff2": Teff2_true, "N1": N1, "N2": N2,
}
lc_params = {
    "A1": A1, "A2": A2, "lmda": lmda,
    "beta1": beta1, "beta2": beta2,
    "c1": c1, "d1": d1, "c2": c2, "d2": d2, "l3": l3,
}

binary = ew.binary(b_params)
R1 = binary.roche1.Rp * binary.a
R2 = binary.roche2.Rp * binary.a
print(f"R1 = {R1:.2f} R2 = {R2:.2f} a = {binary.a:.2f}")

# Datos sintéticos
np.random.seed(42)
N = 200
f = 0.2
Sphase = np.sort(np.concatenate((0.5 * np.random.rand(N), -0.5 * np.random.rand(N))))
Sflux = ew.LC(binary, lc_params, phases=Sphase)
Smag = -2.5 * np.log10(Sflux)
Smag_err = 2e-2
Smag += np.abs(f * Smag) * np.random.randn(2 * N)
Smag += Smag_err * np.random.randn(2 * N)

obs_data = {"phase": Sphase, "mag": Smag, "mag_err": Smag_err}

phases = np.linspace(-0.5, 0.5, 35)
print(f"mu2_true = {mu2_true}  incl_true = {incl_true}  Teff2_true = {Teff2_true}")

# ── 2. Prior predictivo ──────────────────────────────────────────────────────

priors = {
    "mu2":   (0.35, 0.05),
    "incl":  (84.0, 5.0),
    "Teff2": (50000, 10000),
}

print("\nGraficando priors...")
ew.mcmc.plot_priors(priors)
plt.savefig("test_priors.png", dpi=150, bbox_inches="tight")
print("Guardado: test_priors.png")

print("\nGraficando prior predictivo...")
ew.mcmc.plot_prior_predictive(b_params, lc_params, priors, phases, obs_data, nsamples=200)
plt.savefig("test_prior_curves.png", dpi=150, bbox_inches="tight")
print("Guardado: test_prior_curves.png")

# ── 3. Ejecutar MCMC ─────────────────────────────────────────────────────────

print("\nEjecutando MCMC...")
result = ew.mcmc.run_mcmc(
    b_params, lc_params, priors, phases, obs_data,
    nwalkers=16, nsteps=300,
    nthreads=1, progress=True, outfile="test_mcmc.npz",
)

# ── 4. Análisis ──────────────────────────────────────────────────────────────

print("\n--- Resultados ---")
fit = ew.mcmc.best_fit(result)
errs = ew.mcmc.uncertainties(result, fit)

print(f"\nValores verdaderos: mu2={mu2_true}, incl={incl_true}, Teff2={Teff2_true}")

# ── 5. Gráficos ──────────────────────────────────────────────────────────────

ew.mcmc.plot_chains(result)
plt.savefig("test_chains.png", dpi=150, bbox_inches="tight")
print("Guardado: test_chains.png")

ew.mcmc.plot_lc(result, fit)
plt.savefig("test_lc.png", dpi=150, bbox_inches="tight")
print("Guardado: test_lc.png")

try:
    ew.mcmc.plot_corner(result, fit)
    plt.savefig("test_corner.png", dpi=150, bbox_inches="tight")
    print("Guardado: test_corner.png")
except ImportError:
    print("corner no disponible, se omite corner plot")

print("\nListo.")
