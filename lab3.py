"""ЛР 3, варіант 2. Запуск: python lab3.py (numpy, scipy, matplotlib)."""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WAVE = 2.6  # см
SIZE = {"E": 11.0, "H": 11.0}  # b_p та a_p, см
HALF = 1 / np.sqrt(2)
COLORS = {"E": "#ae391d", "H": "#155692"}


def factors(angle, plane):
    """Модуль множника розкриву та множник Гюйгенса, кут у градусах."""
    t = np.radians(angle)
    x = SIZE[plane] / WAVE * np.abs(np.sin(t))
    if plane == "E":
        aperture = np.sinc(x)
    else:
        # cos(πx)/(1−4x²) у стійкій формі, границя при x=1/2 дорівнює π/4.
        aperture = np.pi / 2 * np.sinc(x - 0.5) / (1 + 2*x)
    return np.abs(aperture), (1 + np.cos(t)) / 2


def field(angle, plane):
    a, g = factors(angle, plane)
    return a * g


def directions(plane, peaks=False):
    """Напрямки нулів або оцінки максимумів за § 3.7."""
    ratio = SIZE[plane] / WAVE
    start = (1 if plane == "E" else 1.5) + (0.5 if peaks else 0)
    x = np.arange(start, ratio + 1e-12, 1)
    return np.degrees(np.arcsin(np.minimum(x/ratio, 1)))


def analyze(plane):
    zeros = directions(plane)
    half = brentq(lambda t: field(t, plane) - HALF, 0, zeros[0])
    peaks = []
    # Перевіряємо також неповну пелюстку між останнім нулем і 90°.
    for left, right in zip(zeros, [*zeros[1:], 90]):
        if right <= left:
            continue
        result = minimize_scalar(lambda t: -field(t, plane),
                                 bounds=(left, right), method="bounded")
        angle = result.x
        value = field(angle, plane)
        peaks.append((angle, value, 20*np.log10(value)))
    return half, zeros, np.array(peaks)


def plot(plane, out):
    h, zeros, peaks = analyze(plane)
    t = np.linspace(0, 90, 9001)
    y = field(t, plane)
    aperture, g = factors(t, plane)
    color = COLORS[plane]
    width = f"{2*h:.2f}°".replace(".", ",")
    fig, (ax, zoom) = plt.subplots(2, 1, figsize=(8, 4.65), height_ratios=[2, 1],
                                   layout="constrained")
    ax.plot(t, g, "--", color="#647485", label="Множник Гюйгенса")
    ax.plot(t, aperture, ":", lw=2, color="#008170", label="Множник розкриву")
    ax.plot(t, y, color=color, lw=2, label=f"Площина {plane}")
    ax.hlines(HALF, 0, h, color="black", ls="--", lw=1)
    ax.vlines(h, 0, HALF, color="black", ls="--", lw=1)
    ax.scatter(h, HALF, color=color, zorder=5)
    ax.annotate(f"({h:.2f}°; 0,707)".replace(".", ","), (h, HALF),
                xytext=(12, 0.73), arrowprops={"arrowstyle": "->"})
    ax.set(xlim=(0, 90), ylim=(-0.03, 1.05), ylabel="Амплітуда",
           title=f"{plane}     •     λ = 2,6 см     •     11 × 11 см     •     Ширина {width}")
    ax.legend(loc="center right", fontsize=9)
    zoom.plot(t, y, lw=2, color=color)
    zoom.set(xlim=(zeros[0] - 1, 90), ylim=(-0.07*peaks[0,1], 1.35*peaks[0,1]),
             xlabel="Кут θ, °", ylabel="Бічні пелюстки")
    for a in (ax, zoom):
        a.grid(color="#d5dde5", lw=0.6)
        a.scatter(zeros, np.zeros_like(zeros), color="black", s=18, zorder=4)
        a.scatter(peaks[:,0], peaks[:,1], color=color, s=22, zorder=4)
    for i, (angle, value, _) in enumerate(peaks, 1):
        zoom.annotate(f"{i}", (angle, value), xytext=(0, 5),
                      textcoords="offset points", ha="center")
    fig.savefig(out / f"{plane}.png", dpi=230)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6), subplot_kw={"projection": "polar"})
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    ax.set_thetagrids(np.arange(-90, 91, 15))
    ax.set_ylim(0, 1)
    ax.set_yticks([.2,.4,.6,.8,1])
    ax.grid(color="#ccd7e0", lw=.65)
    a = np.radians(t)
    for sign in (-1, 1):
        ax.plot(sign*a, y, color=color, lw=2)
        ax.plot(sign*a, np.full_like(a, HALF), "--", lw=1, color="#00786c")
        ray = sign*np.radians(h)
        ax.plot([ray, ray], [0, HALF], ":", color="black")
        ax.scatter(ray, HALF, color=color, zorder=5)
        ax.scatter(sign*np.radians(peaks[:,0]), peaks[:,1], color=color, s=10)
        for z in zeros:
            ax.plot([sign*np.radians(z)]*2, [0, .63], ":", lw=.85, color="#596675")
    ax.text(.5, .15, f"{plane}     •     рівень 0,707     •     ширина {width}",
            transform=ax.transAxes, ha="center", color=color, weight="bold")
    fig.savefig(out / f"{plane}_polar.png", dpi=230, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    for p in SIZE:
        half, nulls, maxima = analyze(p)
        print(f"{p}: ширина {2*half:.4f}°, нулі ±{np.round(nulls, 4)}°")
        print("Оцінки за § 3.7, градуси:", np.round(directions(p, True), 4))
        print("Кут (°), амплітуда, рівень (дБ)")
        for angle, value, db in maxima:
            print(f"{angle:8.4f} {value:9.6f} {db:8.3f}")
        print(f"F(90°) = {field(90, p):.6f}")
        plot(p, Path.cwd())
