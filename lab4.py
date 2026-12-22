"""ЛР 4, варіант 2. Запуск: python lab4.py (numpy, scipy, matplotlib)."""
from pathlib import Path
import numpy as np
from scipy.special import j1
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L, D, WAVE, GAP = 23.7, 2.3, 3.2, 8.0  # см
EPS = 2.2
# Рис. 4.7 при d/(2λ) = 0,3594. Ординати для εr = 2 та 2,5.
V = np.interp(EPS, [2, 2.5], [0.865, 0.755])
XI = 1 / V
OPT = 1 + WAVE / (2 * L)
LEVEL = 1 / np.sqrt(2)


def factors(angle, xi=XI):
    t = np.radians(angle)
    u = L / WAVE * (xi - np.cos(t))
    wave = np.sinc(u) / np.sinc(L / WAVE * (xi - 1))
    x = np.pi * D / WAVE * np.sin(t)
    element = np.divide(2*j1(x), x, out=np.ones_like(x), where=(x != 0))
    array = np.cos(np.pi * GAP / WAVE * np.sin(t))
    return wave, element, array


def field(angle, rods, plane, xi=XI, full=True):
    wave, element, array = factors(angle, xi)
    value = wave * (element if full else 1)
    if plane == "E":
        value *= np.cos(np.radians(angle))
    if rods == 2:
        value *= array
    return np.abs(value)


def zeros(rods, plane, xi=XI):
    # Для цього варіанта πd/λ менше від першого додатного нуля J1.
    m = np.arange(1, int(xi * L / WAVE) + 1)
    c = xi - m * WAVE / L
    z = list(np.degrees(np.arccos(c[(c >= 0) & (c < 1)])))
    if rods == 2:
        x = (np.arange(int(GAP/WAVE)+1) + 0.5) * WAVE / GAP
        z.extend(np.degrees(np.arcsin(x[x <= 1])))
    if plane == "E":
        z.append(90.0)
    return np.unique(z)


def analyze(rods, plane, xi=XI, full=True):
    def f(t):
        return field(t, rods, plane, xi, full)
    z = zeros(rods, plane, xi)
    half = brentq(lambda a: f(a)-LEVEL, 0, z[0])
    peaks = []
    for left, right in zip(z, [*z[1:], 90]):
        if right <= left:
            continue
        a = minimize_scalar(lambda x: -f(x), bounds=(left, right),
                            method="bounded", options={"xatol": 1e-10}).x
        if right == 90 and f(90) > f(a):
            a = 90.0
        b = f(a)
        peaks.append((a, b, 20*np.log10(b)))
    return half, z, np.array(peaks)


def fmt(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def plot(rods, out):
    t = np.linspace(0, 90, 18001)
    colors = {"E": "#ab361e", "H": "#15568a"}
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.75), layout="constrained")
    fig2, polar = plt.subplots(1, 2, figsize=(9, 3.55),
                               subplot_kw={"projection": "polar"})
    fig2.subplots_adjust(left=.05, right=.95, wspace=.25, bottom=.0, top=1)
    for plane, ax, pol in zip("EH", axes, polar):
        h, z, peaks = analyze(rods, plane)
        color = colors[plane]
        y = field(t, rods, plane)
        ax.plot(t, y, color=color, lw=1.85)
        ax.set(xlim=(-1, 91), ylim=(-.055, 1.06), xticks=np.arange(0, 91, 10),
               yticks=[0,.25,.5,LEVEL,1], yticklabels=["0","0,25","0,50","0,707","1"],
               ylabel=f"F{plane}(θ)")
        ax.grid(color="#dce0e5", lw=.65)
        ax.axhline(LEVEL, color="#00786c", ls="--", lw=1)
        ax.vlines(h, 0, LEVEL, color="#00786c", ls="--")
        ax.scatter(h, LEVEL, color="#00786c", zorder=5)
        ax.scatter(z, np.zeros_like(z), color="black", marker="x", s=29, zorder=5)
        ax.scatter(peaks[:,0], peaks[:,1], color=color, s=22, zorder=4)
        for i,(angle,value,_) in enumerate(peaks,1):
            ax.annotate(str(i),(angle,value),xytext=(0,7),
                        textcoords="offset points",ha="center",fontsize=9)
        ax.text(26,.845,f"{plane}     θ½ = {fmt(h)}°     •     2θ½ = {fmt(2*h)}°",
                color=color,fontsize=12,weight="bold")
        pol.set_theta_zero_location("N")
        pol.set_theta_direction(-1)
        pol.set_thetamin(-90)
        pol.set_thetamax(90)
        pol.set_thetagrids(np.arange(-90,91,30))
        pol.set_ylim(0,1)
        pol.set_yticks([.25,.5,.75,1])
        pol.set_yticklabels(["0,25","0,5","0,75","1"],fontsize=8)
        pol.grid(color="#c8d1d8",lw=.6)
        for sign in (-1,1):
            a = sign*np.radians(t)
            pol.plot(a,y,color=color,lw=1.6)
            pol.plot(a, np.full_like(a,LEVEL),color="#00786c",ls="--",lw=1)
            pol.scatter(sign*np.radians(h),LEVEL,s=19,color="#00786c",zorder=4)
            pol.scatter(sign*np.radians(peaks[:,0]),peaks[:,1],s=9,color=color)
            for ray in sign*np.radians(z):
                pol.plot([ray,ray],[0,.66],":",color="#50575e",lw=.65)
        pol.text(.5,.086,f"{plane}   •   {fmt(2*h)}°",transform=pol.transAxes,
                 color=color,ha="center",fontsize=13,weight="bold")
    axes[-1].set_xlabel("Кут θ, °")
    fig.savefig(out / f"linear_{rods}.png", dpi=240)
    fig2.savefig(out / f"polar_{rods}.png", dpi=240, bbox_inches="tight",pad_inches=.05)
    plt.close(fig)
    plt.close(fig2)


if __name__ == "__main__":
    print(f"ξ = {XI:.6f}, ξопт = {OPT:.6f}")
    for n in (1, 2):
        for p in "EH":
            h, z, side = analyze(n, p)
            print(f"{n} / {p}: ширина {2*h:.4f}°, нулі ±{z.round(4)}°")
            print("Кут (°), амплітуда, рівень (дБ)")
            for angle, value, db in side:
                print(f"{angle:8.4f} {value:12.6g} {db:9.3f}")
        plot(n, Path.cwd())
