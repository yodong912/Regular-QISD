import math

def h(x):
    if x <= 0 or x >= 1:
        return 0.0
    return -x * math.log2(x) - (1 - x) * math.log2(1 - x)

def evaluate(R, b, v, z):
    (theta, active) = z[:2]
    masses = [active * (1 - theta) / b, active * theta / b]
    lam = sum((mu * width for (mu, width) in zip(masses, [v, v + 1]))) - R + 1 / b
    fx = fy = rx = ry = gamma = 0.0
    groups = []
    for (j, (mu, width)) in enumerate(zip(masses, [v, v + 1])):
        tau = z[2 + j]
        cx = (1 - tau) * z[4 + j]
        wx = tau / 2 + cx
        cy = (1 - wx) * z[6 + j]
        wy = wx / 2 + cy
        lv = math.log2(width)
        fx += mu * (h(wx) + wx * lv)
        fy += mu * (h(wy) + wy * lv)
        rx += mu * (tau + (1 - tau) * h(z[4 + j]) + cx * lv)
        ry += mu * (wx + (1 - wx) * h(z[6 + j]) + cy * lv)
        gamma += mu * (-h(tau) - tau * math.log2(width / b) - (1 - tau) * math.log2(1 - width / b))
        groups.append(dict(width=width, mass=mu, tau=tau, x=wx, y=wy, cx=cx, cy=cy))
    levels = [0.0, fy / 2, fy - ry, 2 * fy - ry - rx, fx - rx, 2 * fx - rx - lam]
    return dict(time=gamma + max(levels), memory=max(0.0, fy / 2, fy - ry, fx - rx),
        ell=lam, rx=rx, ry=ry, fx=fx, fy=fy, gamma=gamma, levels=levels, groups=groups, inactive_mass=(1 - active) / b,
        x=list(map(float, z)), v=v)
