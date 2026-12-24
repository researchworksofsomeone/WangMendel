"""Writes the ten chaotic series of the article to data/<name>.csv.

    python data/make_chaotic.py

Trajectories of chaotic systems amplify rounding errors, so the files can differ from ours after many steps on another
platform. The checksum in src/common.py then refuses the file; results/forecasts_main.csv.gz holds the test values we used."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def mackey_glass_map(n=1082, tau=17):
    """tau = 17: the unit-step map x(t+1) = 0.9 x(t) + 0.2 x(t-17) / (1 + x(t-17)^10), first values 1.2 and 1.0, zero history."""
    x = [1.2, 1.0]
    while len(x) < n:
        d = x[-1 - tau] if len(x) > tau else 0.0
        x.append(0.9 * x[-1] + 0.2 * d / (1 + d ** 10))
    return np.array(x)


def mackey_glass_euler(n, tau=30, dt=0.1, every=10, burn=500):
    """tau = 30: Euler steps of 0.1, one value per time unit."""
    lag = int(round(tau / dt)); hist = [1.2] * (lag + 1); out = np.empty(n)
    for i in range((burn + n) * every):
        xt, xd = hist[-1], hist[-1 - lag]
        hist.append(xt + dt * (0.2 * xd / (1 + xd ** 10) - 0.1 * xt))
        if len(hist) > 4 * lag:
            del hist[:len(hist) - 2 * lag]
        if (i + 1) % every == 0 and (i + 1) // every > burn:
            out[(i + 1) // every - burn - 1] = hist[-1]
    return out


def rk4(f, s0, n, dt, every, burn):
    """First coordinate of a trajectory, one value every `every` Runge-Kutta steps of length dt."""
    s, out, t = np.array(s0, float), np.empty(n), 0.0
    for i in range(burn + n):
        for _ in range(every):
            k1 = f(t, s); k2 = f(t + dt / 2, s + dt / 2 * k1); k3 = f(t + dt / 2, s + dt / 2 * k2); k4 = f(t + dt, s + dt * k3)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += dt
        if i >= burn:
            out[i - burn] = s[0]
    return out


def lorenz(n, burn=500):
    """Lorenz-63 (sigma = 10, rho = 28, beta = 8/3), step 0.01, one value per three steps."""
    f = lambda t, v: np.array([10 * (v[1] - v[0]), v[0] * (28 - v[2]) - v[1], v[0] * v[1] - 8 / 3 * v[2]])
    return shifted(f, 0.01, 3, n, burn)


def rossler(n, burn=1000):
    """Roessler (a = b = 0.2, c = 5.7), step 0.05, one value per two steps."""
    f = lambda t, v: np.array([-v[1] - v[2], v[0] + 0.2 * v[1], 0.2 + v[2] * (v[0] - 5.7)])
    return shifted(f, 0.05, 2, n, burn)


def shifted(f, dt, every, n, burn):
    """Runge-Kutta from (1, 1, 1), sampled after steps 1, 1 + every, 1 + 2 every, ..."""
    v, out = np.array([1.0, 1.0, 1.0]), []
    for i in range((n + burn) * every):
        k1 = f(0, v); k2 = f(0, v + dt / 2 * k1); k3 = f(0, v + dt / 2 * k2); k4 = f(0, v + dt * k3)
        v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i % every == 0:
            out.append(v[0])
    return np.array(out[burn:burn + n])


def lorenz96(n, N=40, F=8.0):
    """Lorenz-96, step 0.01, one value per five steps."""
    s0 = F + 0.01 * np.random.default_rng(0).standard_normal(N)
    f = lambda t, v: (np.roll(v, -1) - np.roll(v, 2)) * np.roll(v, 1) - v + F
    return rk4(f, s0, n, 0.01, 5, 2000)


def duffing(n):
    """x'' + 0.3 x' - x + x^3 = 0.5 cos(1.2 t), one value per 0.3 time units."""
    f = lambda t, s: np.array([s[1], -0.3 * s[1] + s[0] - s[0] ** 3 + 0.5 * np.cos(1.2 * t)])
    return rk4(f, [0.1, 0.0], n, 0.01, 30, 500)


def chua(n):
    """Chua's circuit (alpha = 15.6, beta = 28, m0 = -1.143, m1 = -0.714), one value per 0.05 time units."""
    a, b, m0, m1 = 15.6, 28.0, -1.143, -0.714
    g = lambda x: m1 * x + 0.5 * (m0 - m1) * (abs(x + 1) - abs(x - 1))
    f = lambda t, s: np.array([a * (s[1] - s[0] - g(s[0])), s[0] - s[1] + s[2], -b * s[1]])
    return rk4(f, [0.7, 0.0, 0.0], n, 0.01, 5, 2000)


def henon(n, burn=1000):
    x, y, out = 0.1, 0.1, np.empty(n)
    for i in range(burn + n):
        x, y = 1 - 1.4 * x * x + y, 0.3 * x
        if i >= burn:
            out[i - burn] = x
    return out


def ikeda(n, u=0.9, burn=1000):
    x, y, out = 0.1, 0.1, np.empty(n)
    for i in range(burn + n):
        t = 0.4 - 6.0 / (1.0 + x * x + y * y)
        x, y = 1 + u * (x * np.cos(t) - y * np.sin(t)), u * (x * np.sin(t) + y * np.cos(t))
        if i >= burn:
            out[i - burn] = x
    return out


def main():
    x = lorenz(4000)
    series = {'MackeyGlass': mackey_glass_map(), 'x_mackey_glass30': mackey_glass_euler(4000),
              'lorenz': x[-3000:], 'lorenz_noisy': (x + 0.01 * x.std() * np.random.default_rng(1).normal(size=len(x)))[-3000:],
              'rossler': rossler(4000)[-3000:], 'heldout_lorenz96': lorenz96(LORENZ96_N)[-4000:], 'x_henon': henon(4000),
              'x_ikeda': ikeda(4000), 'x_duffing': duffing(4000), 'x_chua': chua(4000)}
    for name, v in series.items():
        pd.DataFrame({'value': v}).to_csv(os.path.join(HERE, name + '.csv'), index=False)
        print(f'{name:18s} {len(v)} values')


LORENZ96_N = 10000          # the last 4,000 of 10,000 values are used

if __name__ == '__main__':
    main()
