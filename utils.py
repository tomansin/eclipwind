"""
utils.py
--------
Funciones auxiliares para el modelo de sistema binario con lóbulos de Roche.

Incluye:
- Constantes físicas y astronómicas.
- Resolución de la ecuación de Kepler.
- Potencial de Roche y sus derivadas parciales.
- Gravedad superficial y normal exterior.
- Función de Planck y oscurecimiento al limbo.
- Profundidad óptica por scattering Thomson (viento estelar).
- Transformaciones de coordenadas.

Referencias
-----------
Antokhina (1988)          Potencial de Roche, oscurecimiento al limbo y
                          gravitacional, efecto de reflexión.
Antokhina (1996)          Potencial de Roche y sistema de referencia
                          co-rotante.
Antokhina et al. (2013)   Profundidad óptica por scattering Thomson en el
                          viento estelar (ec. 1-3), ley de velocidad β (ec. 4)
                          y geometría del viento (Fig. 2).
Kopal (1959)              Potencial de Roche.
van Hamme (1993)          Oscurecimiento al limbo con ley raíz cuadrada.
von Zeipel (1924)         Oscurecimiento gravitacional (ley de von Zeipel).
Lamers & Cassinelli (1999) Ley de velocidad β del viento estelar.
Čokina et al. (2021)      Algoritmo de visibilidad de los elementos de
                          superficie durante el eclipse (§8).
"""

import numpy as np
from matplotlib.path import Path
from scipy.integrate import fixed_quad
from scipy.optimize import newton
from scipy.spatial import ConvexHull, QhullError

pi = np.pi
cos = np.cos
sin = np.sin
sqrt = np.sqrt
kB = 1.380649                # ×10⁻²³ J/K  (constante de Boltzmann)
h = 6.62607015               # ×10⁻³⁴ J·s  (constante de Planck)
c = 2.99792458               # ×10⁸  m/s   (velocidad de la luz)
sigmaB = 5.670373E-8         # W·m⁻²·K⁻⁴  (constante de Stefan-Boltzmann)
sigmaT = 6.6524587321E-29    # m2
G = 6.6743E-11               # N*m2/kg2=m3/kg/s2
mp = 1.67262192369E-27       # kg
Rsun = 6.96E8                # m
Msun = 1.988409870698051E+30 # kg

# Nodos y pesos de Gauss-Legendre para la cuadratura de la profundidad óptica
# del viento. Son los mismos 40 nodos que usa scipy.integrate.fixed_quad(n=40);
# se precalculan para aplicarlos de forma vectorizada sobre todos los elementos
# de superficie (ver ``_gl_segment``).
_TAU_GL_N = 40
_TAU_GL_X, _TAU_GL_W = np.polynomial.legendre.leggauss(_TAU_GL_N)

# KEPLER

def f_E(E, e, M):
    """Ecuación de Kepler: E - e·sin(E) - M = 0."""
    return E - e*sin(E) - M

def fp_E(E, e, M):
    """Derivada de la ecuación de Kepler respecto a E: 1 - e·cos(E)."""
    return 1 - e*cos(E)

def kepler(phase, e, omega):
    """
    Resuelve la ecuación de Kepler y retorna el ángulo orbital y la separación.

    Parameters
    ----------
    phase : float or ndarray
        Fase orbital (0–1).
    e : float
        Excentricidad orbital.
    omega : float
        Argumento del periastro [rad].

    Returns
    -------
    theta : float or ndarray
        Ángulo orbital verdadero + omega [rad].
    D : float or ndarray
        Separación orbital normalizada al semieje mayor.
    """
    if e==0:
        theta = 2*pi*phase
        D = np.ones_like(phase)

    else:
        M = phase*2*pi

        E = newton(f_E, M, fprime=fp_E, args=(e,M))

        nu = 2 * np.arctan(sqrt((1+e)/(1-e)) * np.tan(E/2))
        D = (1-e**2)/(1+e*cos(nu))
        theta = nu + omega

    return theta, D

# ROCHE

def omg(r, q, lda, nu, D=1, omg0=0):
    """
    Potencial de Roche de la primaria en coordenadas esféricas (r, lda, nu).

    lda = cos(eta), nu = sin(eta)·sin(phi), donde eta y phi son los ángulos
    polar y azimutal en el frame de la primaria.

    Parameters
    ----------
    r : float
        Distancia radial desde la primaria [unidades de separación orbital].
    q : float
        Razón de masas M2/M1.
    lda : float
        cos(eta): coseno del ángulo polar.
    nu : float
        sin(eta)·sin(phi): componente azimutal del ángulo polar.
    D : float
        Separación orbital normalizada (default: 1).
    omg0 : float
        Valor de referencia del potencial (default: 0); se resta al resultado.

    Returns
    -------
    float
        Valor del potencial Ω(r) - omg0.
    """
    return 1/r + q * (1/sqrt(D**2+r**2-2*lda*r*D) - lda*r/D**2) + (1+q)/2 * r**2 * (1-nu**2) - omg0

def omg2(r, q, lda, nu, D=1, omg0=0):
    """
    Potencial de Roche de la secundaria (equivalente a omg con q → 1/q).

    Parameters
    ----------
    r, q, lda, nu, D, omg0 : ver ``omg``.

    Returns
    -------
    float
        Potencial de Roche en el frame de la secundaria.
    """
    return omg(r, q, lda, nu, D)/q + 1/2*(q-1)/q - omg0

def omgcuad(x, y, z, q, D=1):
    """
    Potencial de Roche de la primaria en coordenadas cartesianas.

    Parameters
    ----------
    x, y, z : float
        Coordenadas cartesianas en el frame de la primaria.
    q : float
        Razón de masas M2/M1.
    D : float
        Separación orbital normalizada (default: 1).

    Returns
    -------
    float
        Valor del potencial Ω(x, y, z).
    """
    return 1/sqrt(x**2+y**2+z**2) + q * (1/sqrt((D-x)**2 + y**2 + z**2) - x/D**2) + (q+1)/2 * (x**2+y**2)

def DomgDx(x, y, z, q, D=1):
    """
    Derivada parcial ∂Ω/∂x del potencial de Roche de la primaria.

    Parameters
    ----------
    x, y, z, q, D : ver ``omgcuad``.

    Returns
    -------
    float
    """
    return -x/(x**2+y**2+z**2)**(3/2)  +  q * (D-x) / ((D-x)**2+y**2+z**2)**(3/2)  +  (1+q)*x  -  q/D**2

def DomgDy(x, y, z, q, D=1):
    """
    Derivada parcial ∂Ω/∂y del potencial de Roche de la primaria.

    Parameters
    ----------
    x, y, z, q, D : ver ``omgcuad``.

    Returns
    -------
    float
    """
    return -y * (1/(x**2+y**2+z**2)**(3/2)  +  q / ((D-x)**2+y**2+z**2)**(3/2) - (1+q))

def DomgDz(x, y, z, q, D=1):
    """
    Derivada parcial ∂Ω/∂z del potencial de Roche de la primaria.

    Parameters
    ----------
    x, y, z, q, D : ver ``omgcuad``.

    Returns
    -------
    float
    """
    return -z * (1/(x**2+y**2+z**2)**(3/2) + q / ((D-x)**2+y**2+z**2)**(3/2))

# GRAV

def calc_g(x, y, z, q, D):
    """
    Módulo de la gravedad superficial |∇Ω| en un punto de la superficie de Roche.

    Parameters
    ----------
    x, y, z : float
        Coordenadas cartesianas del punto.
    q : float
        Razón de masas M2/M1.
    D : float
        Separación orbital normalizada.

    Returns
    -------
    float
        Módulo del gradiente del potencial de Roche.
    """
    return np.sqrt(abs(DomgDx(x,y,z,q,D))**2 + abs(DomgDy(x,y,z,q,D))**2 + abs(DomgDz(x,y,z,q,D))**2)


def Dsqrt(cogam, c, d):
    """
    Factor de oscurecimiento al limbo de van Hamme (ley raíz cuadrada).

    D(γ) = 1 - c·(1 - cos γ) - d·(1 - √cos γ)

    Referencia: van Hamme (1993).

    Parameters
    ----------
    cogam : float or ndarray
        cos(γ), ángulo entre la normal y la línea de visión.
    c, d : float
        Coeficientes de oscurecimiento al limbo.

    Returns
    -------
    float or ndarray
        Factor de oscurecimiento en cada elemento.
    """
    return 1-c*(1-cogam)-d*(1-sqrt(cogam))


def cosgamma(theta, irad, l, m, n):
    """
    Coseno del ángulo entre la normal exterior y la dirección al observador.

    Parameters
    ----------
    theta : float
        Ángulo orbital que define la dirección al observador [rad].
    irad : float
        Inclinación orbital [rad].
    l, m, n : ndarray
        Componentes de la normal exterior en cada elemento de superficie.

    Returns
    -------
    ndarray
        cos(γ) para cada elemento; positivo indica cara visible.
    """
    return -sin(irad)*(l*cos(theta)+m*sin(theta)) + n*cos(irad)


def eclip(theta_A, irad, xA, yA, zA, xB_common, yB_common, zB_common):
    """
    Máscara de eclipse para los elementos de superficie de la estrella A,
    ocultada por la estrella B.

    Implementa el algoritmo de ELISa (Čokina et al. 2021, §8):
    1. Proyectar la cara visible de B sobre el plano del cielo.
    2. Calcular el convex hull* de esa proyección → polígono P (silueta de B).
    3. Verificar qué elementos de A caen dentro de P.
    * Contorno formado por los puntos en B que forman un casco convexo
    
    Parameters
    ----------
    theta_A : float
        Ángulo orbital que define la dirección al observador en el frame de A.
        Corresponde al theta usado en ``cosgamma`` para A.
    irad : float
        Inclinación orbital [rad].
    xA, yA, zA : ndarray
        Puntos de superficie visibles de la estrella eclipsada (A),
        en el frame de A.
    xB_common, yB_common, zB_common : ndarray
        Puntos de superficie visibles de la estrella ocultante (B),
        ya transformados al frame de A.
        Transformación: si B tiene puntos (x2, y2, z2) en su propio frame,
        en el frame de A son (D - x2, -y2, z2).

    Returns
    -------
    eclip_mask : ndarray of int
        1 = visible, 0 = eclipsado.

    Notes
    -----
    La verificación es binaria (dentro/fuera del hull). Los elementos
    en el borde de la silueta no se tratan como parcialmente eclipsados.
    """
    # Dirección al observador en el frame de A
    d_obs = np.array([
        -sin(irad) * cos(theta_A),
        -sin(irad) * sin(theta_A),
         cos(irad),
    ])

    # Base ortonormal del plano del cielo (perpendicular a d_obs)
    # e1: en el plano orbital, perpendicular a d_obs
    e1 = np.array([sin(theta_A), -cos(theta_A), 0.0])
    # e2: completa la base (producto vectorial)
    e2 = np.cross(d_obs, e1)

    # Proyección de B sobre el plano del cielo
    uB = xB_common * e1[0] + yB_common * e1[1] + zB_common * e1[2]
    vB = xB_common * e2[0] + yB_common * e2[1] + zB_common * e2[2]

    pts_B = np.column_stack([uB, vB])

    # Convex hull de la silueta de B
    if len(pts_B) < 3:
        return np.ones(len(xA), dtype=int)

    try:
        hull = ConvexHull(pts_B)
        hull_verts = pts_B[hull.vertices]
        # Path cerrado (el último punto repite el primero)
        outline_B = Path(np.vstack([hull_verts, hull_verts[0]]))
    except QhullError:
        return np.ones(len(xA), dtype=int)

    # Proyección de A sobre el mismo plano
    uA = xA * e1[0] + yA * e1[1] + zA * e1[2]
    vA = xA * e2[0] + yA * e2[1] + zA * e2[2]

    pts_A = np.column_stack([uA, vA])

    # Elementos de A dentro de la silueta de B → eclipsados
    inside = outline_B.contains_points(pts_A)

    eclip_mask = np.ones(len(xA), dtype=int)
    eclip_mask[inside] = 0

    return eclip_mask

def B(lda, T):
    """
    Función de Planck proporcional (sin prefactor 2hc²/λ⁵).

    Retorna el factor de distribución espectral de Bose-Einstein, suficiente
    para calcular flujos relativos normalizados.

    Parameters
    ----------
    lda : float
        Longitud de onda [Å].  Ejemplo: 4400 → luz azul (0.44 µm).
    T : float or ndarray
        Temperatura [K].

    Returns
    -------
    float or ndarray
        Factor de Planck proporcional a la intensidad específica.

    Notes
    -----
    Las constantes h, c, kB se almacenan sin sus potencias de 10 (ver módulo).
    Las divisiones /10000 (Å → µm) y /1000 (K → kK) compensan exactamente
    esos factores para que el exponente hc/λkT sea adimensional y correcto.
    """
    # lda/10000: Å → µm  |  T/1000: K → kK  (ajuste a escala de las constantes)
    return 1 / (np.exp(h*c / (lda/10000 * kB * T/1000)) - 1)


# VIENTO

# Descripción de la velocidad
def V_beta(r, rWR, vinf, beta, V0=10):
    """
    Perfil de velocidad beta del viento estelar.

    v(r) = V0 + (V∞ - V0)·(1 - r*/r)^β

    Referencias: Antokhina et al. (2013), ec. 4; Lamers & Cassinelli (1999).

    Parameters
    ----------
    r : float
        Distancia al centro de la estrella [m].
    rWR : float
        Radio de la estrella [m].
    vinf : float
        Velocidad terminal del viento [km/s].
    beta : float
        Exponente del perfil de velocidad.
    V0 : float, optional
        Velocidad inicial en la superficie [km/s] (default: 10).

    Returns
    -------
    float
        Velocidad en r [km/s].
    """
    return np.where(r <= rWR, V0, V0 + (vinf - V0) * (1 - rWR / r) ** beta)

# Descripción de la absorción por scattering thomson dada v(r)
def alfa(r, p, rWR, vinf, Mpunto, beta, ze=0.5):
    """
    Integrando de la profundidad óptica por scattering Thomson.

    Corresponde a:
        α(r) = A / (r · v(r) · √(r² - p²))
    donde A = ζ_e · σ_T · Ṁ / (4π · m_p).

    Referencias: Antokhina et al. (2013), ec. 1 y 3.

    Parameters
    ----------
    r : float
        Distancia al centro del viento [m].
    p : float
        Parámetro de impacto [m].
    rWR : float
        Radio de la estrella de viento [m].
    vinf : float
        Velocidad terminal [km/s].
    Mpunto : float
        Tasa de pérdida de masa [Msun/yr].
    beta : float
        Exponente del perfil de velocidad.
    ze : float, optional
        Fracción de electrones libres por protón (default: 0.5).

    Returns
    -------
    float
        Valor del integrando [m⁻¹].
    """
    if r < rWR:
        return np.inf

    denom_sq = r ** 2 - p ** 2
    if denom_sq < 1e-30 * r ** 2:   # p ≈ r: singularidad integrable en r = p
        return np.inf

    Mpunto_si = Mpunto * Msun / 31557600   # Msun/yr → kg/s
    A = ze * sigmaT * Mpunto_si / (4 * pi * mp)
    v = V_beta(r, rWR, vinf, beta) * 1000  # km/s → m/s

    return A / (r * v * sqrt(denom_sq))

def _alfa_s(s, p, rWR, vinf, Mpunto, beta, ze=0.5):
    """
    Integrando de tau bajo el cambio de variable s = sqrt(r² - p²).
 
    La sustitución elimina la singularidad integrable de alfa en r = p:
        alfa(r) dr  =  A / (r · v(r) · √(r²-p²)) dr
                    =  A / (r² · v(r)) ds,   con r = sqrt(p² + s²).
 
    El integrando resultante es suave en todo s ≥ 0.
 
    Parameters
    ----------
    s : float
        Variable de integración s = sqrt(r² - p²) [m].
    p, rWR, vinf, Mpunto, beta, ze : ver ``alfa``.
 
    Returns
    -------
    float
        Valor del integrando en la variable s [m⁻¹].
    """
    r = np.sqrt(p**2 + s**2)
    Mpunto_si = Mpunto * Msun / 31557600   # Msun/yr → kg/s
    A = ze * sigmaT * Mpunto_si / (4 * pi * mp)
    v = V_beta(r, rWR, vinf, beta) * 1000  # km/s → m/s
    return np.where(r < rWR, 0.0, A / (r**2 * v))
 
 
def _alfa_s_vec(s, p, rWR, A, vinf, beta):
    """Versión vectorizada de ``_alfa_s`` con la constante ``A`` precalculada.

    ``s``, ``p`` y ``rWR`` pueden ser arrays de cualquier forma (broadcast).
    Se usa en ``_gl_segment`` para integrar todos los elementos de superficie
    de una fase en una sola operación.
    """
    r = sqrt(p * p + s * s)
    # ``max(r, rWR)`` evita dividir por cero y reproduce V_beta: para r <= rWR
    # el perfil vale V0 = 10 km/s; para r > rWR es la ley beta habitual.
    rs = np.maximum(r, rWR)
    v = np.where(
        r <= rWR,
        10.0,
        10.0 + (vinf - 10.0) * (1.0 - rWR / rs) ** beta,
    ) * 1000.0
    denom = r * r * v
    return np.where(r < rWR, 0.0, A / np.where(denom > 0.0, denom, 1.0))


def _gl_segment(a, b, p, rWR, A, vinf, beta):
    """Integra ``_alfa_s`` en ``[a, b]`` para todos los elementos a la vez.

    Usa los mismos ``_TAU_GL_N`` nodos de Gauss-Legendre que
    ``fixed_quad(..., n=40)``, mapeados a cada intervalo. Un intervalo de
    ancho nulo (``a == b``) aporta cero.

    Parameters
    ----------
    a, b, p : ndarray, shape (N,)
        Límites de integración y parámetro de impacto por elemento.
    rWR, A, vinf, beta : float
        Parámetros del viento.

    Returns
    -------
    ndarray, shape (N,)
    """
    half = 0.5 * (b - a)
    s = half[:, None] * _TAU_GL_X[None, :] + 0.5 * (a + b)[:, None]
    f = _alfa_s_vec(s, p[:, None], rWR, A, vinf, beta)
    return half * (f @ _TAU_GL_W)


def _tau_batch(ptA, rS, vinf, Mpunto, beta, ze=0.5, sec=False):
    """``_tau_scalar`` vectorizado sobre ``N`` elementos (``ptA`` de forma (3,N)).

    Reproduce exactamente el mismo esquema que la versión escalar (tres tramos
    de Gauss-Legendre de 40 nodos), pero sin el bucle de Python ni las
    llamadas a ``scipy.integrate.fixed_quad``.
    """
    x, y, z = ptA[0], ptA[1], ptA[2]
    p = sqrt(x * x + y * y)                 # parámetro de impacto
    r0 = sqrt(p * p + z * z)                # distancia radial del elemento

    r_start = np.maximum(r0, rS)
    s_start = sqrt(np.maximum(r_start * r_start - p * p, 0.0))
    s_near = sqrt(np.maximum((10.0 * rS) ** 2 - p * p, 0.0))
    s_max = sqrt(np.maximum((1000.0 * rS) ** 2 - p * p, 0.0))

    A = ze * sigmaT * (Mpunto * Msun / 31557600.0) / (4.0 * pi * mp)

    # Tramo delantero: [s_start, s_near] + [s_near, s_max] si s_start < s_near;
    # si no, un único tramo [s_start, s_max].
    near = s_start < s_near
    a1 = s_start
    b1 = np.where(near, s_near, s_max)
    a2 = np.where(near, s_near, 0.0)
    b2 = np.where(near, s_max, 0.0)
    t = _gl_segment(a1, b1, p, rS, A, vinf, beta)
    t += _gl_segment(a2, b2, p, rS, A, vinf, beta)

    # Tramo trasero (solo si el elemento está detrás de la estrella de viento).
    if not sec:
        p_eff = np.maximum(p, rS)
        s_peff = sqrt(np.maximum(p_eff * p_eff - p * p, 0.0))
        s0 = np.abs(z)
        rear = (z < 0.0) & (s_peff < s0)
        a3 = np.where(rear, s_peff, 0.0)
        b3 = np.where(rear, s0, 0.0)
        t += 2.0 * _gl_segment(a3, b3, p, rS, A, vinf, beta)

    return t


# Calculo de profundidad optica
def _tau_scalar(ptA, rS, vinf, Mpunto, beta, ze=0.5, sec=False):
    """
    Profundidad óptica por scattering Thomson a lo largo de la línea de visión.
 
    Utiliza el cambio de variable s = sqrt(r² - p²) (ver ``_alfa_s``) para
    eliminar la singularidad integrable de ``alfa`` en r = p, permitiendo
    integrar hasta infinito sin warnings numéricos.
 
    τ = ∫_{s_start}^{∞} _alfa_s ds  [tramo delantero]
      + 2 · ∫_{s_peff}^{s0} _alfa_s ds  [tramo trasero, si ptA[2] < 0]

    donde s = sqrt(r² - p²), s_start = sqrt(r_start² - p²),
    s_peff  = sqrt(p_eff² - p²),  s0 = |ptA[2]|.

    Referencias: Antokhina et al. (2013), ec. 1 y 2. La singularidad
    integrable en r = p se elimina con el cambio de variable, en lugar de la
    integración con QAGS que usan los originales.

    Parameters
    ----------
    ptA : array_like, shape (3,)
        Posición del elemento en el frame del viento [m]; eje z hacia el observador.
    rS : float
        Radio de la estrella de viento (límite interno del viento) [m].
    vinf : float
        Velocidad terminal del viento [km/s].
    Mpunto : float
        Tasa de pérdida de masa [Msun/yr].
    beta : float
        Exponente del perfil de velocidad.
    ze : float, optional
        Fracción de electrones libres por protón (default: 0.5).
    sec : bool, optional
        Si True, omite la corrección por el tramo trasero (default: False).
 
    Returns
    -------
    float
        Profundidad óptica integrada.
    """
    p  = sqrt(ptA[0]**2 + ptA[1]**2)   # parámetro de impacto
    r0 = sqrt(p**2 + ptA[2]**2)         # distancia radial del elemento
 
    r_start = max(r0, rS)
    s_start = sqrt(max(r_start**2 - p**2, 0.0))
 
    args = (p, rS, vinf, Mpunto, beta, ze)

    # Tramo delantero dividido en campo cercano [s_start, s_near] y
    # lejano [s_near, s_max]. Truncar en s_max = 1000·rS introduce un
    # error < 0.1 % porque el integrando decae como 1/s² allí.
    s_near = sqrt(max((10  * rS)**2 - p**2, 0.0))
    s_max  = sqrt(max((1000 * rS)**2 - p**2, 0.0))
    if s_start < s_near:
        t_near, _ = fixed_quad(_alfa_s, s_start, s_near, args=args, n=40)
        t_far,  _ = fixed_quad(_alfa_s, s_near,  s_max,  args=args, n=40)
        t = t_near + t_far
    else:
        t, _ = fixed_quad(_alfa_s, s_start, s_max, args=args, n=40)

    # Tramo trasero: rayo que pasa por r = p_eff antes de llegar al observador.
    # p_eff = max(p, rS) evita integrar dentro de la estrella.
    if ptA[2] < 0 and not sec:
        p_eff  = max(p, rS)
        s_peff = sqrt(max(p_eff**2 - p**2, 0.0))
        s0     = abs(ptA[2])
        if s_peff < s0:
            t2, _ = fixed_quad(_alfa_s, s_peff, s0, args=args, n=40)
            t += 2 * t2

    return t


def tau(ptA, rS, vinf, Mpunto, beta, ze=0.5, sec=False):
    """
    Profundidad óptica por scattering Thomson. Versión batch.

    Acepta un único punto ``ptA`` de forma ``(3,)`` o un array de N puntos
    de forma ``(3, N)``. En el caso batch retorna un array de forma ``(N,)``.

    Parameters
    ----------
    ptA : array_like, shape (3,) or (3, N)
        Posición(es) en el frame del viento [m].
    rS, vinf, Mpunto, beta, ze, sec : ver ``_tau_scalar``.

    Returns
    -------
    float or ndarray of shape (N,)
        Profundidad óptica integrada para cada punto.
    """
    ptA = np.asarray(ptA)
    if ptA.ndim == 2:
        if ptA.shape[1] == 0:
            return np.empty(0, dtype=float)
        return _tau_batch(ptA, rS, vinf, Mpunto, beta, ze, sec)
    return _tau_scalar(ptA, rS, vinf, Mpunto, beta, ze, sec)


# Pasar posiciones a sistema Antokhina13
def r2rA(r, theta, irad, comp):
    """
    Transforma un punto de la superficie de Roche al frame del viento (Antokhina 2013).

    Convierte coordenadas del frame co-rotante de la componente ``comp`` al
    frame proyectado sobre la línea de visión, con el eje z apuntando al observador.

    Referencia: Antokhina et al. (2013), Fig. 2 (geometría y sistema de
    coordenadas del modelo con viento).

    Parameters
    ----------
    r : array_like, shape (3,) or (3, N)
        Posición(es) (x, y, z) en el frame co-rotante de la componente.
        Si es (3, N), transforma N puntos simultáneamente.
    theta : float
        Ángulo orbital actual [rad] (define la dirección al observador).
    irad : float
        Inclinación orbital [rad].
    comp : int
        1 → primaria (centrada en el origen, compañera en x=D).
        2 → secundaria (centrada en el origen, compañera en x=D).

    Returns
    -------
    ndarray, shape (3,) o (3, N)
        Posición(es) en el frame del viento [unidades de separación orbital].
        El eje z apunta hacia el observador.
    """
    x = y = z = 0.0
    if comp == 1:
        x = 1 - r[0]
        y = -r[1]
        z = r[2]
    elif comp == 2:
        x = r[0]
        y = r[1]
        z = r[2]
    # A sistema estacionario
    xs = x*cos(theta) + y*sin(theta)
    ys = -x*sin(theta) + y*cos(theta)
    zs = z
    # A proyectado en la línea de la visual
    xl = xs*cos(-irad) + zs*sin(-irad)
    yl = ys
    zl = -xs*sin(-irad) + zs*cos(-irad)
    return  np.array([xl,yl,zl])


# PARÁMETROS

def route_params(param_names, combo, b_params, w_params, wO_params):
    """Distribuye los valores de una combinación a b_params, w_params y wO_params."""
    b_over  = {}
    w_over  = {}
    wO_over = {}
    for name, val in zip(param_names, combo):
        if name.startswith("wO:"):
            wO_over[name[3:]] = val
        elif name.startswith("w:"):
            w_over[name[2:]] = val
        else:
            b_over[name] = val
    bp  = {**b_params,  **b_over}
    wp  = ({**w_params,  **w_over}  if w_params  is not None else None)
    wOp = ({**wO_params, **wO_over} if wO_params is not None else None)
    return bp, wp, wOp