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

Referencia: Antokhina (1988, 2013)
"""

import numpy as np
from scipy.optimize import newton
from scipy.integrate import quad
from scipy.spatial import ConvexHull
from matplotlib.path import Path

pi = np.pi
cos = np.cos
sin = np.sin
sqrt = np.sqrt
kB = 1.380649                # E-23 #j/K
h = 6.62607015               # E-34 # j*s
c = 2.99792458               # m*s
sigmaB = 5.670373E-8         # W*m^-1*K^-4
sigmaT = 6.6524587321E-29    # m2
G = 6.6743E-11               # N*m2/kg2=m3/kg/s2
mp = 1.67262192369E-27       # kg
Rsun = 6.96E8                # m
Msun = 1.988409870698051E+30 # kg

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

def omgcuad2(x, y, z, q, D=1):
    """
    Potencial de Roche de la secundaria en coordenadas cartesianas.

    Parameters
    ----------
    x, y, z, q, D : ver ``omgcuad``.

    Returns
    -------
    float
        Valor del potencial en el frame de la secundaria.
    """
    return omgcuad(x, y, z, q, D)/q + 1/2*(q-1)/q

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

def DomgDx2(x, y, z, q, D=1):
    """
    Derivada parcial ∂Ω/∂x del potencial de Roche de la secundaria.

    Parameters
    ----------
    x, y, z, q, D : ver ``omgcuad``.

    Returns
    -------
    float
    """
    return -x/(x**2+y**2+z**2)**(3/2)  +  q * (D-x) / ((D-x)**2+y**2+z**2)**(3/2)  -  (1+q)*(1-x)  +  1/D**2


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
    except Exception:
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
        Longitud de onda [µm * 10000] (es decir, en unidades de 10⁻⁴ µm = Å·10).
    T : float or ndarray
        Temperatura [K / 1000] (es decir, en unidades de kK).

    Returns
    -------
    float or ndarray
        Factor de Planck proporcional a la intensidad específica.
    """
    return 1 / (np.exp(h*c/(lda/10000*kB*T/1000)) -1)


# NORMAL

def norm(x, y, z, q, D):
    """
    Componentes de la normal exterior unitaria en un punto de la superficie de Roche.

    La normal exterior apunta en la dirección de -∇Ω normalizado.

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
    l, m, n : float
        Componentes (x, y, z) del vector normal unitario exterior.
    """
    mod_grad = calc_g(x,y,z,q,D)

    l = -DomgDx(x,y,z,q,D)/mod_grad
    m = -DomgDy(x,y,z,q,D)/mod_grad
    n = -DomgDz(x,y,z,q,D)/mod_grad

    return l, m, n



# VIENTO

# Descripción de la velocidad
def V_beta(r, rWR, vinf, beta, V0=10):
    """
    Perfil de velocidad beta del viento estelar.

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
    if r <= rWR:
        return V0
    return V0 + (vinf - V0) * (1 - rWR / r) ** beta

# Descripción de la absorción por scattering thomson dada v(r)
def alfa(r, p, rWR, vinf, Mpunto, beta, ze=0.5):
    """
    Integrando de la profundidad óptica por scattering Thomson.

    Corresponde a:
        α(r) = A / (r · v(r) · √(r² - p²))
    donde A = ζ_e · σ_T · Ṁ / (4π · m_p).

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
    r = sqrt(p**2 + s**2)
    if r < rWR:
        return 0.0   # dentro de la estrella: sin viento
    Mpunto_si = Mpunto * Msun / 31557600   # Msun/yr → kg/s
    A = ze * sigmaT * Mpunto_si / (4 * pi * mp)
    v = V_beta(r, rWR, vinf, beta) * 1000  # km/s → m/s
    return A / (r**2 * v)
 
 
# Calculo de profundidad optica
def tau(ptA, rS, vinf, Mpunto, beta, ze=0.5, sec=False):
    """
    Profundidad óptica por scattering Thomson a lo largo de la línea de visión.
 
    Utiliza el cambio de variable s = sqrt(r² - p²) (ver ``_alfa_s``) para
    eliminar la singularidad integrable de ``alfa`` en r = p, permitiendo
    integrar hasta infinito sin warnings numéricos.
 
    τ = ∫_{s_start}^{∞} _alfa_s ds  [tramo delantero]
      + 2 · ∫_{s_peff}^{s0} _alfa_s ds  [tramo trasero, si ptA[2] < 0]
 
    donde s = sqrt(r² - p²), s_start = sqrt(r_start² - p²),
    s_peff  = sqrt(p_eff² - p²),  s0 = |ptA[2]|.
 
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
 
    # Tramo delantero: s_start → ∞.
    # Se divide en campo cercano [s_start, s_near] y lejano [s_near, ∞)
    # para dar más puntos de cuadratura donde el integrando es grande (r ~ rS).
    s_near = sqrt(max((10 * rS)**2 - p**2, 0.0))
    if s_start < s_near:
        t_near, _ = quad(_alfa_s, s_start, s_near, args=args, limit=100)
        t_far,  _ = quad(_alfa_s, s_near,  np.inf, args=args, limit=100)
        t = t_near + t_far
    else:
        t, _ = quad(_alfa_s, s_start, np.inf, args=args, limit=100)
 
    # Tramo trasero: rayo que pasa por r = p_eff antes de llegar al observador.
    # p_eff = max(p, rS) evita integrar dentro de la estrella.
    if ptA[2] < 0 and not sec:
        p_eff  = max(p, rS)
        s_peff = sqrt(max(p_eff**2 - p**2, 0.0))
        s0     = abs(ptA[2])   # = sqrt(r0² - p²)
        if s_peff < s0:
            t2, _ = quad(_alfa_s, s_peff, s0, args=args, limit=200)
            t += 2 * t2
 
    return t

# Pasar posiciones a sistema Antokhina13
def r2rA(r, theta, irad, comp):
    """
    Transforma un punto de la superficie de Roche al frame del viento (Antokhina 2013).

    Convierte coordenadas del frame co-rotante de la componente ``comp`` al
    frame proyectado sobre la línea de visión, con el eje z apuntando al observador.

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