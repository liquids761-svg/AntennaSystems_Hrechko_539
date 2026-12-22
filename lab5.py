"""ЛР 5, варіант 2. Запуск: python lab5.py (numpy, scipy, matplotlib)."""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WAVE, A, D, LENGTH = 3.2, 2.3, 4.0, 2.0  # см
N, NU = 5, 0
GUIDE = WAVE / np.sqrt(1 - (WAVE/(2*A))**2)
K = 2*np.pi / WAVE
XI = 2*np.pi*D/GUIDE - NU*np.pi
HALF = 1/np.sqrt(2)


def slot(angle, length=WAVE/2):
    """Формули (5.9), (5.15). Кут від нормалі, повна довжина щілини."""
    t = np.radians(angle)
    s = np.abs(np.sin(t))
    x = K*length/2
    # Різниця косинусів без втрати точності при |θ| → 90°.
    return (x*np.cos(t)/(1+s) * np.sinc(x*(1-s)/(2*np.pi))
            * np.sin(x*(1+s)/2)/(1-np.cos(x)))


def array(angle):
    psi = K*D*np.sin(np.radians(angle)) - XI
    # Зведення фази до [-π, π) усуває невизначеність при ψ = 2πq.
    u = (psi/(2*np.pi) + .5) % 1 - .5
    return np.abs(np.sinc(N*u)/np.sinc(u))


def field(angle, plane="H", length=WAVE/2):
    if plane == "E":
        return np.ones_like(angle, dtype=float)
    return slot(angle, length)*array(angle)


def directions():
    m = np.arange(-20, 21)
    s = (XI + 2*np.pi*m/N)/(K*D)
    valid = np.abs(s) <= 1
    angles = np.degrees(np.arcsin(s[valid]))
    maxima = m[valid] % N == 0
    return np.r_[-90., angles[~maxima], 90.], angles[maxima]


def analyze(length=WAVE/2):
    def f(t):
        return field(t, length=length)
    z, _ = directions()
    peaks = []
    for left, right in zip(z[:-1], z[1:]):
        res = minimize_scalar(lambda t: -f(t), bounds=(left,right), method="bounded",
                              options={"xatol": 1e-10})
        peaks.append(res.x)
    peaks = np.array(peaks)
    i = np.argmax(f(peaks))
    scale = f(peaks[i])
    level = lambda t: f(t)/scale - HALF
    edges = np.array([brentq(level,z[i],peaks[i]),brentq(level,peaks[i],z[i+1])])
    return z, peaks, f(peaks)/scale, scale, edges


def fmt(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def plots(out):
    z, peaks, v, scale, edges = analyze()
    t = np.linspace(-90, 90, 18001)
    h = field(t)/scale
    blue, red, green = "#154f85", "#b33618", "#007564"
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.1), layout="constrained")
    ax, bx = axes
    ax.plot(t, slot(t), color=green, ls="--", label="Одиночна щілина")
    ax.plot(t, array(t), color="#694598", label="Множник решітки")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,1.22), ncol=2, frameon=False)
    ax.set_ylabel("Модуль множника")
    bx.plot(t,h,color=blue,lw=2)
    bx.axhline(HALF,ls="--",color=green,lw=1)
    bx.vlines(edges,0,HALF,color=green,ls=":")
    bx.scatter(edges,[HALF]*2,color=green,zorder=4)
    bx.scatter(z,np.zeros_like(z),marker="x",c="black",s=27,zorder=4)
    bx.scatter(peaks,v,s=19,c=red,zorder=4)
    for i,(angle,value) in enumerate(zip(peaks,v),1):
        bx.annotate(str(i),(angle,value),xytext=(0,5),textcoords="offset points",
                    ha="center",color=red,fontsize=9)
    bx.text(-84,.88,"Ширина "+fmt(np.ptp(edges))+"°",color=blue,weight="bold")
    bx.set(xlabel="Кут θ, °",ylabel="Нормована амплітуда H")
    for a in axes:
        a.set(xlim=(-92,92),ylim=(-.05,1.14),xticks=np.arange(-90,91,15))
        a.set_yticks([0,.25,.5,HALF,1],["0","0,25","0,50","0,707","1"])
        a.grid(color="#dce1e6",lw=.6)
    fig.savefig(out/"H.png",dpi=230)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 2.45),layout="constrained")
    ax.plot(t,field(t,"E"),color=red,lw=2)
    ax.axhline(HALF,ls="--",color=green)
    ax.set(xlim=(-90,90),ylim=(0,1.12),xticks=np.arange(-90,91,15),
           xlabel="Кут θ, °",ylabel="Нормована амплітуда E")
    ax.set_yticks([0,.25,.5,HALF,1],["0","0,25","0,50","0,707","1"])
    ax.grid(color="#dce1e6",lw=.6)
    fig.savefig(out/"E.png",dpi=230)
    plt.close(fig)

    fig, pol = plt.subplots(1,2,figsize=(9,4),subplot_kw={"projection":"polar"})
    fig.subplots_adjust(left=.05,right=.95,wspace=.25,bottom=0,top=1)
    for a,plane,y,col in zip(pol,["E","H"],[field(t,"E"),h],[red,blue]):
        a.set_theta_zero_location("N")
        a.set_theta_direction(-1)
        a.set_thetamin(-90)
        a.set_thetamax(90)
        a.set_thetagrids(np.arange(-90,91,30))
        a.set_ylim(0,1.035)
        a.set_yticks([.25,.5,.75,1])
        a.set_yticklabels(["0,25","0,5","0,75","1"],fontsize=8)
        a.grid(color="#c8d1d8",lw=.6)
        a.plot(np.radians(t),y,color=col,lw=2)
        a.plot(np.radians(t),np.full_like(t,HALF),color=green,ls="--",lw=1)
        if plane=="H":
            a.scatter(np.radians(peaks),v,color=red,s=12,zorder=3)
            a.scatter(np.radians(edges),[HALF]*2,color=green,s=15,zorder=4)
            for ray in np.radians(z):
                a.plot([ray,ray],[0,.85],":",color="#50575e",lw=.85)
        label = "E   •   F = 1" if plane=="E" else "H   •   "+fmt(np.ptp(edges))+"°"
        a.text(.5,.12,label,transform=a.transAxes,color=col,ha="center",weight="bold")
    fig.savefig(out/"polar.png",dpi=240,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


if __name__ == "__main__":
    print(f"λхв = {GUIDE:.6f} см, k = {K:.6f} рад/см, ξ = {XI:.6f} рад")
    print("E: F = 1, перетинів рівня 0,707 немає")
    for length in (WAVE/2, LENGTH):
        z, p, v, scale, edges = analyze(length)
        print(f"H: L = {length} см, ширина {np.ptp(edges):.4f}°, межі {edges.round(4)}°")
        print("Нулі, °:", z.round(4))
        print("Кут (°)    Амплітуда   Рівень (дБ)")
        for angle,value in zip(p,v):
            print(f"{angle:8.4f}  {value:10.6f}  {20*np.log10(value):9.3f}")
    plots(Path.cwd())
