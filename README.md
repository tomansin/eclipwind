# eclipwind

Modelo de curvas de luz para sistemas binarios eclipsantes con lóbulos de Roche y vientos estelares.

Basado en Antokhina (1988, 1996, 2013).

## Características

- Sistema binario con lóbulos de Roche (2 componentes)
- Cálculo de curvas de luz con:
  - Oscurecimiento al limbo (ley raíz cuadrada de van Hamme)
  - Reflexión
  - Oscurecimiento gravitacional
  - Luz de tercera componente (l3, fracción del flujo total)
- Soporte para vientos estelares:
  - Viento WR (secundaria) con perfil β
  - Viento O (primaria)
  - Scattering Thomson
- Ajuste por **MCMC bayesiano** (`mcmc.py`): muestreo de la distribución posterior con `emcee`
  - Jitter aditivo para modelar el ruido intrínseco de los datos
  - Reanudación de corridas y guardado intermedio
  - Diagnóstico de convergencia (τ, ESS)
  - Detección y descarte de walkers no convergentes
  - Nivel de confianza (σ) configurable en análisis y gráficos
- Generación de scripts para ejecución en background (nohup)
- Control de corridas en background: listarlas (`find_runs`) y detener el grupo de procesos completo (`kill_runs`)
- Grilla de fases no uniforme, con más puntos en los eclipses (`make_phase_grid`)
- Visualización: corner plots, cadenas MCMC, log-probabilidad, curvas de luz y prior predictivo

## Instalación

```bash
git clone https://github.com/tomansin/eclipwind.git
cd eclipwind
pip install numpy scipy matplotlib emcee corner
```

## Uso básico

```python
import numpy as np
import eclipwind as ew

# Parámetros del sistema binario
b_params = {
    'p': 5.22, 'q': 0.5, 'asini': 50.0,
    'incl': 80.0, 'mu1': 0.6, 'mu2': 0.4,
    'Teff1': 39000, 'Teff2': 60000,
    'N1': 30, 'N2': 20,
}

# Parámetros fotométricos
lc_params = {
    'A1': 1, 'A2': 1, 'passband': 'TESS',
    'beta1': 0.25, 'beta2': 0.25,
    'c1': -0.26, 'd1': 0.68, 'c2': -0.25, 'd2': 0.67,
}

# Crear sistema binario
binary = ew.Binary(b_params)

# Calcular curva de luz
phases = np.linspace(-0.5, 0.5, 100)
flux = ew.LC(binary, lc_params, phases=phases)
```

## Ajuste MCMC

```python
import eclipwind.mcmc as mcmc

# Definir priors gaussianos {nombre: (media, sigma)}
priors = {
    'mu2': (0.4, 0.05),
    'incl': (80.0, 5.0),
    'Teff2': (60000, 10000),
}

# Correr MCMC
result = mcmc.run_mcmc(
    b_params, lc_params, priors, phases, obs_data,
    nwalkers=32, nsteps=5000,
    save_interval=500,
    outfile="mcmc_result.npz",
)

# Analizar resultados
mcmc.best_fit(result)
mcmc.diagnostics(result)
mcmc.plot_corner(result, sigma=2.0)
mcmc.plot_lc(result, savefig="lc.png")
```

### Grilla de fases

La curva modelo se evalúa en una grilla de fases y después se interpola a las fases observadas. Con pocos puntos, la interpolación introduce error justo en los eclipses, que es donde el gradiente es más fuerte. `make_phase_grid` arma una grilla no uniforme con más densidad en los mínimos:

```python
phases = mcmc.make_phase_grid(n=300)   # ~300 puntos en [-0.5, 0.5]
```

Por defecto reparte 40 % de los puntos en el eclipse primario (`|φ| ≤ 0.12`), 15 % en cada flanco del secundario (`|φ| ≥ 0.44`) y el resto, en partes iguales, en las zonas fuera de eclipse. Los argumentos `primary`, `secondary`, `frac_primary` y `frac_secondary` permiten adaptar los cortes a otro sistema. La grilla incluye exactamente −0.5 y 0.5 y es estrictamente creciente.

Cuando la grilla tiene al menos 8 puntos ordenados, el likelihood interpola la curva modelo con una spline cúbica; si no, usa interpolación lineal. Las fases observadas tienen que caer dentro de la grilla: fuera de ese rango la spline extrapola.

### Reanudar una corrida

`nsteps` son los pasos **nuevos** a agregar; las cadenas se concatenan.

```python
result = mcmc.run_mcmc(
    b_params, lc_params, priors, phases, obs_data,
    nwalkers=32, nsteps=2500,   # pasos nuevos
    resume="mcmc_result.npz",   # outfile se infiere
)
```

### Ejecución en background

```python
mcmc.make_mcmc_script(
    b_params, lc_params, priors, phases, obs_data,
    nwalkers=32, nsteps=5000, nthreads=8,
    save_interval=500,
    outfile="mcmc_result.npz",
    script_path="run_mcmc.py",
)
```

```bash
nohup python run_mcmc.py > run_mcmc.log 2>&1 &
```

### Detener corridas en background

`find_runs` lista las corridas activas, tanto el proceso principal como los workers del pool:

```python
mcmc.find_runs()                 # run_mcmc*.py del directorio actual
mcmc.find_runs("run_mcmc.py")    # un script puntual
```

`kill_runs` mata el grupo de procesos completo, así no quedan workers huérfanos. Manda `SIGTERM` y, si los procesos no terminan en `timeout` segundos, escala a `SIGKILL`:

```python
mcmc.kill_runs(dry_run=True)   # ver qué procesos mataría
mcmc.kill_runs()               # detener las corridas del directorio
```

Nunca toca el proceso actual ni sus ancestros. Si un grupo de procesos comparte procesos ajenos (por ejemplo, una shell), mata solo los PIDs identificados en lugar del grupo.

## API del módulo `mcmc`

### Ejecución

| Función | Descripción |
|---------|-------------|
| `run_mcmc(...)` | Ejecuta el muestreo MCMC (soporta `resume`, `save_interval`, paralelización) |
| `make_mcmc_script(...)` | Genera un script autónomo para lanzar con nohup |
| `run_script(path)` | Lanza un script generado como proceso desconectado |
| `find_runs(script, directory)` | Lista las corridas activas (`pid`, `script`, `pgrp`, `session`, worker/script) |
| `kill_runs(script, directory, sig, timeout, dry_run)` | Detiene las corridas y sus workers; `dry_run=True` solo lista |
| `make_phase_grid(n, primary, secondary, frac_primary, frac_secondary)` | Grilla de fases no uniforme en `[-0.5, 0.5]`, con más puntos en los eclipses |

### Análisis

| Función | Descripción |
|---------|-------------|
| `best_fit(result, burnin, sigma)` | Mejor modelo (mediana) con incertezas, derivados (`mu1`, `mu2`, `Rp1`, `Rp2`), modelo completo (`model`) e impresión del ajuste |
| `diagnostics(result, fit, burnin)` | Convergencia (τ, ESS, ratio) y bondad del ajuste |
| `identify_bad_walkers(result, burnin, n_sigma, method, alpha)` | Detecta walkers atascados por log-probabilidad y/o distancia en el espacio de parámetros |
| `drop_walkers(result, idx)` | Devuelve el resultado sin los walkers indicados |

`best_fit` reporta, además de los parámetros muestreados, los derivados: los factores de llenado `mu1`/`mu2` y los radios polares de Roche `Rp1`/`Rp2` (adimensionales, en unidades de `a`). Su incerteza sale de los percentiles del posterior, muestra a muestra.

El dict que devuelve tiene estas claves:

| clave | contenido |
|-------|-----------|
| `best` | valor mediano de cada parámetro **muestreado** |
| `derived` | `mu1`, `mu2`, `Rp1`, `Rp2` como `(valor, -error, +error)` |
| `model` | el juego completo de parámetros, listo para volver a evaluar el modelo: `b_params`, `lc_params`, `w_params`, `wO_params`, con los valores muestreados reemplazando a los fijos |
| `params_unc` | `(valor, -error, +error)` de cada parámetro muestreado, al mismo `sigma` |
| `chi2_red`, `chi2_red_raw` | bondad del ajuste, con y sin jitter |
| `N_data`, `N_params`, `burnin_used` | metadatos del ajuste |
| `flat_samples`, `flat_log_prob` | el posterior aplanado |

`model` se arma con los parámetros fijos de la corrida más los valores muestreados encima, así que alcanza con:

```python
fit = mcmc.best_fit(result)
b = ew.Binary(fit["model"]["b_params"])
lc = ew.LC(b, fit["model"]["lc_params"],
           w_params=fit["model"]["w_params"],
           wO_params=fit["model"]["wO_params"])
```

Si se muestrearon `musum` y `muratio`, en `model["b_params"]` ya vienen resueltos como `mu1` y `mu2`.

### Reparametrización de los factores de llenado

En vez de muestrear `mu1` y `mu2`, se pueden muestrear `musum` y `muratio`:

```python
priors = {
    "musum":   (1.15, 0.05),   # mu1 + mu2
    "muratio": (1.03, 0.05),   # mu2 / mu1
    "incl":    (75, 1),
    "w:logQ":  (-8.60, 0.2),
    "jitter":  (0.01, 0.01),
}
bounds = {
    "jitter":  (0.0, None),
    "musum":   (1e-6, None),
    "muratio": (1e-6, None),
}
```

`mcmc.py` resuelve `mu1 = musum/(1 + muratio)` y `mu2 = musum*muratio/(1 + muratio)` antes de evaluar el modelo, y valida que ambos queden en el rango físico `0 < mu <= 1` (si no, la muestra se rechaza). Los priors son gaussianos directos sobre `musum`/`muratio`, **sin Jacobiano**. Es reparametrización geométrica (con `q` fijo, `muratio` es proporcional a la razón de radios `R2/R1`); no elimina la degeneración de la posterior, pero elimina la fuerte anticorrelación `mu1`–`mu2` y mejora la mezcla.

Se pueden muestrear los dos esquemas en la misma corrida, siempre que `musum`/`muratio` y `mu1`/`mu2` no se pisen.

`identify_bad_walkers` combina dos criterios con `method="both"` (default):

- `logprob`: el `log_prob` medio del walker está más de `n_sigma` MAD por debajo de la mediana. Detecta walkers en zonas de baja probabilidad.
- `distance`: el vector de parámetros medio del walker está a más de `sqrt(chi2.ppf(1-alpha, ndim))` Mahalanobis del centro del ensemble. **Detecta walkers atascados en otra región aunque su `log_prob` sea igual o mayor**, algo que el criterio `logprob` no ve cuando la posterior está degenerada.

Usá `method="distance"` si la cadena es degenerada, o subí `n_sigma` (por ejemplo `3.0`) si el criterio `logprob` marca falsos positivos por ruido. Sacar walkers atascados no siempre mejora τ: si la ensemble en bloque deriva lentamente a lo largo de una cresta, la lentitud es colectiva y no se corrige quitando walkers.

### Visualización

| Función | Descripción |
|---------|-------------|
| `plot_chains(result, burnin, savefig)` | Trace plots por parámetro |
| `plot_lnprob(result, burnin, lnprob_cutoff, savefig)` | Log-probabilidad por walker |
| `plot_corner(result, fit, burnin, savefig, sigma)` | Corner plot del posterior |
| `plot_priors(priors, nsamples, savefig, sigma)` | Corner plot de los priors |
| `plot_lc(result, fit, burnin, nsamples, savefig, sigma)` | Curva de luz con banda de incertezas y residuos |
| `plot_prior_predictive(...)` | Prior predictivo sobre los datos |

Todas las funciones de análisis y gráficos aceptan un `dict` de resultado o la ruta a un `.npz`. Las funciones de gráficos aceptan `savefig="archivo.png"` para guardar y `sigma` para el nivel de confianza.

## Módulos

| Módulo | Descripción | Referencia principal |
|--------|-------------|----------------------|
| `binary.py` | Sistema binario con lóbulos de Roche | Antokhina (1988, 1996) |
| `lc.py` | Cálculo de curvas de luz | Antokhina (1988, 2013) |
| `passbands.py` | Integración sobre el bandpass fotométrico | Riello et al. (2021), Ricker et al. (2015) |
| `roche.py` | Superficies de Roche | Antokhina (1988, 1996), von Zeipel (1924) |
| `utils.py` | Funciones auxiliares (Kepler, potencial de Roche, vientos) | Antokhina (1988, 2013), van Hamme (1993), von Zeipel (1924), Lamers & Cassinelli (1999) |
| `mcmc.py` | MCMC bayesiano con emcee | Foreman-Mackey et al. (2013) |

## Modelo y supuestos de la implementación

El modelo sigue el algoritmo de Antokhina et al. (2013), que generaliza la síntesis de curvas de luz en el modelo de Roche (Antokhina 1988, 1996) al caso de una componente con atmósfera extendida (viento).

Diferencias respecto del modelo original, que conviene explicitar en cualquier trabajo donde se use:

- **Radio base del viento.** Antokhina et al. (2013) toman el radio de una esfera con volumen equivalente al del cuerpo de Roche. Aquí se usa el radio polar de la superficie de Roche (`roche.Rp`). Para factores de llenado menores que 1 ambos radios difieren y eso cambia la normalización de la profundidad óptica.
- **Factor de llenado constante.** Antokhina et al. (2013) recomponen μ en cada fase orbital conservando el volumen de los cuerpos. Acá μ y la separación orbital D se mantienen fijos, lo cual es coherente con la restricción a órbitas circulares (e = 0).
- **Parametrización de la tasa de pérdida de masa.** El parámetro `logQ` del viento es propio de esta implementación y se define como log₁₀(Ṁ/v∞), con Ṁ en M⊙/año y v∞ en km/s. La relación entre τ, Ṁ, v(r) y zₑ es la de la ecuación 3 de Antokhina et al. (2013).

Supuestos del modelo que no se modelan y quedan como caveat:

- **Espectro** de cuerpo negro para ambas componentes (la temperatura es un parámetro de escala de flujo).
- **Viento** esférico, liso y sin colisión entre los dos vientos. La razón de electrones zₑ se toma fija (0.5 para el viento WR, 1.0 para el viento O). No se modelan agrupamiento (clumping) ni porosidad del viento.
- **Oscurecimiento al limbo** con coeficientes constantes en λ, evaluados a la λ efectiva de la banda.

## Bandpass fotométrico

`lc_params["passband"]` define el filtro y es **obligatorio**. Opciones: `"TESS"`, `"GaiaG"`, `"GaiaBP"`, `"GaiaRP"`. Las curvas de respuesta viven en `passbands/` y se resuelven por nombre.

El flujo se integra sobre la curva de respuesta en **conteo de fotones**:

```
I(T) = ∫ R(λ) · λ⁻⁴ / (exp(hc/λkT) - 1) dλ
```

El modelo anterior usaba una longitud de onda central (`lmda`) en lugar del filtro. Los resultados guardados con `lmda` siguen funcionando: se recuperan como una banda delta a esa longitud de onda.

Las curvas de respuesta son **relativas** (transmisión del filtro multiplicada por la eficiencia cuántica del detector, sin cero punto). El flujo modelado se normaliza a la cuadratura, así que no hace falta ninguna calibración ni punto cero de banda.

Procedencia de los archivos de respuesta:

| Banda | Archivo | Origen |
|-------|---------|--------|
| `TESS` | `passbands/TESS/tess-response-function-v2.0.csv` | Función de respuesta espectral de TESS, versión 2.0 del POC de TESS (R. Vanderspek, Kavli/MIT), 2020/07/30 |
| `GaiaG`, `GaiaBP`, `GaiaRP` | `passbands/GaiaEDR3_passbands_zeropoints_version2/` | Passbands y puntos cero de Gaia EDR3, archivo de la ESA. El `ReadMe` del directorio trae el bibcode y el DOI |

Dos efectos no se modelan y quedan como caveat:

- **Oscurecimiento al limbo**: los coeficientes `c1,d1,c2,d2` se toman constantes en λ (evaluados a la λ efectiva de la banda), no se integran sobre el filtro. Para estrellas WR/O es una buena aproximación porque su atmósfera es casi gris.
- **Viento**: la atenuación sigue siendo gris (scattering Thomson, independiente de λ); no se incluye dependencia espectral tipo libre-libre.

## Dependencias

- numpy
- scipy
- matplotlib
- emcee (para MCMC)
- corner (para corner plots)

## Referencias

Lo que sigue es lo que sostiene el modelo. El detalle de qué función viene de qué trabajo está en el docstring de cada módulo.

### Modelo de curvas de luz

- Antokhina, E. A. (1988). Synthesis of theoretical lightcurves of close binary systems. *Soviet Astronomy* **32**, 608. (Original en *Astron. Zh.* **65**, 1164.)
- Antokhina, E. A. (1996). Synthesis of theoretical radial velocity curves and light curves for close binary systems with eccentric orbits. *Astronomy Reports* **40**, 483. (Original en *Astron. Zh.* **73**, 532.)
- Antokhina, E. A., Antokhin, I. I. & Cherepashchuk, A. M. (2013). Light curve synthesis for binary systems: the stellar wind effect. *Bulletin of the Crimean Astrophysical Observatory* **109**, 54. DOI: 10.3103/S0190271713010026.
- Antokhina, E. A. & Antokhin, I. I. (2023). Determination of the close binary systems parameters by synthesis methods: from white dwarfs to Wolf-Rayet stars and black holes. *Astronomy Reports* **67**, 876. DOI: 10.1134/S1063772923090019

### Física del modelo

- von Zeipel, H. (1924). The radiative equilibrium of a rotating system of gaseous masses. *MNRAS* **84**, 665. (Ley de oscurecimiento gravitacional, T ∝ g^β.)
- van Hamme, W. (1993). New limb-darkening coefficients for modeling binary star light curves. *Astronomical Journal* **106**, 2096. DOI: 10.1086/116788 (Ley raíz cuadrada del oscurecimiento al limbo.)
- Lamers, H. J. G. L. M. & Cassinelli, J. P. (1999). *Introduction to Stellar Winds*. Cambridge University Press. (Ley β de velocidad del viento.)

### Aplicación a binarias con estrellas Wolf-Rayet

- Lenoir-Craig, G., Antokhin, I. I., Antokhina, E. A., St-Louis, N. & Moffat, A. F. J. (2022). On the nature of the single eclipse per 80d orbit of the H-rich luminous WN star WR22. *Monthly Notices of the Royal Astronomical Society* **510**, 246. DOI: 10.1093/mnras/stab3374

### Bandpass fotométricos

- Ricker, G. R., et al. (2015). Transiting Exoplanet Survey Satellite (TESS). *Journal of Astronomical Telescopes, Instruments, and Systems* **1**, 014003. DOI: 10.1117/1.JATIS.1.1.014003 (curva de respuesta espectral del instrumento.)
- Ricker, G. R., Vanderspek, R., Winn, J. N., Seager, S., et al. (2016). The Transiting Exoplanet Survey Satellite. *Proc. SPIE* **9904**, 99042B. DOI: 10.1117/12.2232071 (misión y pipeline, para cuando se citan los datos y no sólo el filtro.)
- Riello, M., et al. (2021). Gaia Early Data Release 3: photometric content and validation. *Astronomy & Astrophysics* **649**, A3. DOI: 10.1051/0004-6361/202039587

### Algoritmos y software

- Čokina, M., Fedurco, M. & Parimucha, Š. (2021). ELISa: a new tool for fast modelling of eclipsing binaries. *Astronomy & Astrophysics* **652**, A156. DOI: 10.1051/0004-6361/202039171 (§8, visibilidad de los elementos de superficie durante el eclipse.)
- Foreman-Mackey, D., Hogg, D. W., Lang, D. & Goodman, J. (2013). emcee: the MCMC hammer. *Publications of the Astronomical Society of the Pacific* **125**, 306. DOI: 10.1086/670067
- Foreman-Mackey, D. (2016). corner.py: scatterplot matrices in Python. *Journal of Open Source Software* **1**, 24. DOI: 10.21105/joss.00024
