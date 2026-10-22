"""Asymptotic regular-ISD exponents, before and after rounding.

Notation: kappa = k/n; omega = w/n. 
"""
import math
from scipy.optimize import brentq
ALGORITHMS = ('Perm', 'Rep', 'QPrange', 'QBJMM')

def entropy(x):
    if x <= 0 or x >= 1:
        return 0.0
    return -x * math.log2(x) - (1 - x) * math.log2(1 - x)

def density(omega):
    return -omega * math.log2(omega) if omega > 0 else 0.0

def weight_intervals(kappa):
    """All components of 0 <= omega <= min(kappa,1/2), density <= 1-kappa."""
    top = min(kappa, 0.5)
    height = 1 - kappa
    if height >= 1 / (math.e * math.log(2)):
        return [(0.0, top)]
    lower = brentq(lambda w: density(w) - height, 1e-15, 1 / math.e, xtol=1e-15)
    result = [(0.0, min(top, lower))]
    if top > 1 / math.e and density(top) <= height:
        upper = brentq(lambda w: density(w) - height, 1 / math.e, top, xtol=1e-15)
        result.append((upper, top))
    return result

def prange(kappa, omega, quantum=False):
    if omega <= 0 or omega >= kappa:
        return 0.0
    value = -omega * math.log2(1 - kappa + omega)
    return value / 2 if quantum else value

def geometry(kappa, omega, s, active=1.0):
    # nu*n blocks contribute selected coordinates; the others contribute zero.
    b = 1 / omega
    least = (kappa - omega) / (b - 1)
    nu = least + (omega - least) * active
    lower = max(0.0, nu - kappa + omega)
    upper = nu * (b - 1) - kappa + omega
    ell = lower + (upper - lower) * s
    width = (kappa - omega + ell) / nu
    return (ell, width, nu)

def quantum(kappa, omega, z):
    (s, tau, zeta) = map(float, z[:3])
    active = float(z[3]) if len(z) > 3 else 1.0
    (ell, v, nu) = geometry(kappa, omega, s, active)
    xi = (1 - tau) * zeta
    x = tau / 2 + xi
    lv = math.log2(v)
    p = omega * v
    a = nu * (entropy(x) + x * lv) / 2
    rho = nu * (tau + (1 - tau) * entropy(zeta) + xi * lv)
    gamma = nu * (-entropy(tau) - tau * math.log2(p) - (1 - tau) * math.log2(1 - p))
    u = max(0.0, min(0.8 * a, ell / 2))
    return dict(time=gamma / 2 + max(u, 2 * a - 1.5 * u) + max(0.0, u - rho) / 2,
        memory=u, ell=ell, width=v, leaf=a, representations=rho, outer=gamma, nu=nu, x=[s, tau, zeta, active])

def classical(kappa, omega, z):
    (s, tau, zeta, chi) = map(float, z[:4])
    active = float(z[4]) if len(z) > 4 else 1.0
    (ell, v, nu) = geometry(kappa, omega, s, active)
    lv = math.log2(v)
    p = omega * v
    xi = (1 - tau) * zeta
    x = tau / 2 + xi
    eta = (1 - x) * chi
    y = x / 2 + eta
    fx = nu * (entropy(x) + x * lv)
    fy = nu * (entropy(y) + y * lv)
    rx = nu * (tau + (1 - tau) * entropy(zeta) + xi * lv)
    ry = nu * (x + (1 - x) * entropy(chi) + eta * lv)
    gamma = nu * (-entropy(tau) - tau * math.log2(p) - (1 - tau) * math.log2(1 - p))
    levels = [0.0, fy / 2, fy - ry, fx - rx, 2 * fy - ry - rx, 2 * fx - rx - ell]
    return dict(time=gamma + max(levels), memory=max(0.0, fy / 2, fy - ry, fx - rx),
        ell=ell, width=v, fx=fx, fy=fy, rx=rx, ry=ry, outer=gamma, levels=levels, nu=nu,
        x=[s, tau, zeta, chi, active])

def integer_prange(kappa, b, quantum=False):
    if kappa <= 1 / b:
        return 0.0
    avg = b * kappa - 1
    v = math.floor(avg)
    theta = avg - v
    value = -((1 - theta) * math.log2(1 - v / b) + theta * math.log2(1 - (v + 1) / b)) / b
    return value / 2 if quantum else value
