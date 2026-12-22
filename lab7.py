"""ЛР 7, варіант 2. Запуск: python lab7.py (numpy, scipy, matplotlib)."""
from pathlib import Path
import numpy as np
from scipy.special import jv
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WAVE, D, FOCUS = 0.032, 0.9, 0.4  # м
K, R, P = 2*np.pi/WAVE, D/2, 2*FOCUS
V = 3.5*R/P
W = 1.5*V
DEN = 0.74*jv(1,V)/V + 0.13
HALF = 1/np.sqrt(2)


def terms(angle):
    """Три складові формул (7.16) і (7.17)."""
    u = K*R*np.abs(np.sin(np.radians(angle)))
    j0, j1, j2 = [jv(n,u) for n in range(3)]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (V*jv(1,V)*j0-u*j1*jv(0,V))/(V**2-u**2)
        b = j1/u
        c = (u*j1*jv(2,W)-W*jv(1,W)*j2)/(W**2-u**2)
    # Граничні значення в усувних особливостях.
    a = np.where(abs(u-V)<1e-8, (jv(0,V)**2+jv(1,V)**2)/2, a)
    b = np.where(u==0, 0.5, b)
    c = np.where(abs(u-W)<1e-8, (jv(2,W)**2-jv(1,W)*jv(3,W))/2, c)
    return a,b,c


def field(angle, plane):
    a,b,c = terms(angle)
    sign = {"E": 1, "H": -1}[plane]
    return np.cos(np.radians(angle)/2)**2*(0.74*a+0.26*b+sign*0.25*c)/DEN


def analyze(plane):
    def f(t):
        return field(t,plane)
    grid = np.linspace(0,90,18001)
    y = f(grid)
    idx = np.flatnonzero(y[:-1]*y[1:] < 0)
    zeros = np.array([brentq(f,grid[i],grid[i+1]) for i in idx])
    half = brentq(lambda x: f(x)-HALF,0,zeros[0])
    peaks = []
    for left,right in zip(zeros,[*zeros[1:],90]):
        opt = minimize_scalar(lambda x: -abs(f(x)),bounds=(left,right),
                              method="bounded",options={"xatol":1e-10})
        t = opt.x if -opt.fun > abs(f(right)) else right
        value = abs(f(t))
        peaks.append((t,value,20*np.log10(value)))
    return half,zeros,np.array(peaks)


def fmt(x,n=2):
    return f"{x:.{n}f}".replace(".",",").replace("-","−")


def plot(plane, out):
    half,z,m = analyze(plane)
    color = "#15548c" if plane=="H" else "#ac361f"
    green = "#007463"
    t = np.linspace(0,90,36001)
    y = np.abs(field(t,plane))
    fig,axes = plt.subplots(3,1,figsize=(8.6,6.8),layout="constrained",
                            gridspec_kw={"height_ratios":[1,1.5,1.1]})
    for i,ax in enumerate(axes):
        limit = 8.5 if i==1 else 90
        ax.set_xlim(-.01*limit,1.01*limit)
        ax.set_ylim(-.045,1.06)
        ax.set_ylabel("Амплітуда")
        ax.grid(color="#d7dfe6",lw=.6)
        ax.set_axisbelow(True)
        if i==2:
            ax.set_ylim(-80,0)
            ax.set_ylabel("Рівень, дБ")
            ax.set_xlabel("Кут θ, °")
            ax.plot(t,20*np.log10(y.clip(1e-5)),color=color,lw=1.2)
            ax.scatter(m[:,0],m[:,2],s=13,color="#ba5316",zorder=4)
            ax.vlines(z,-80,-74,color="black",lw=1)
        else:
            ax.plot(t,y,color=color,lw=1.8)
            ax.scatter(z,np.zeros_like(z),marker="x",c="black",s=19,zorder=4)
            ax.scatter(m[:,0],m[:,1],color="#ba5316",s=13,zorder=4)
            ax.axhline(HALF,color=green,ls="--",lw=1)
            ax.scatter(half,HALF,color=green,zorder=5)
            ax.set_yticks([0,.25,.5,HALF,1],["0","0,25","0,50","0,707","1"])
    ax = axes[1]
    ax.vlines(half,0,HALF,color=green,ls=":")
    ax.text(2.2,.82,f"{plane}     •     θ½ = {fmt(half,4)}°     •     2θ½ = {fmt(2*half)}°",
            color=color,weight="bold")
    for j,(a,b,_) in enumerate(m[:3],1):
        ax.annotate(f"{j}",(a,b),xytext=(0,6),textcoords="offset points",ha="center")
    axes[0].text(16,.38,"λ = 3,2 см      D = 0,9 м      f = 0,4 м",color=color)
    fig.savefig(out/f"linear_{plane}.png",dpi=230)
    plt.close(fig)

    fig,pol = plt.subplots(1,2,figsize=(9,3.8),subplot_kw={"projection":"polar"})
    fig.subplots_adjust(left=.05,right=.95,wspace=.25,bottom=0,top=1)
    for i,a in enumerate(pol):
        a.set_theta_zero_location("N")
        a.set_theta_direction(-1)
        a.set_thetamin(-90)
        a.set_thetamax(90)
        a.set_thetagrids(np.arange(-90,91,30))
        a.set_ylim(0,1.02)
        a.set_yticks([.25,.5,.75,1])
        a.set_yticklabels(["−60","−40","−20","0"] if i else ["0,25","0,5","0,75","1"],fontsize=8)
        a.grid(color="#c8d1d8",lw=.6)
        for sign in (-1,1):
            angles = sign*np.radians(t)
            radius = np.maximum(0,1+np.log10(y.clip(1e-5))/4) if i else y
            a.plot(angles,radius,color=color,lw=.95 if i else 1.65)
            level = 1+np.log10(HALF)/4 if i else HALF
            a.plot(angles,np.full_like(t,level),color=green,ls="--",lw=.8)
            a.scatter(sign*np.radians(half),level,s=14,color=green,zorder=4)
            a.scatter(sign*np.radians(m[:,0]),1+m[:,2]/80 if i else m[:,1],
                      s=6,color="#ba5316",zorder=3)
            if i:
                for ray in sign*np.radians(z):
                    a.plot([ray,ray],[0,.8],":",color="#50575e",lw=.5)
        label = "Рівень, дБ" if i else "Амплітуда   •   "+fmt(2*half)+"°"
        a.text(.5,.1,label,transform=a.transAxes,color=color,ha="center",weight="bold")
    fig.savefig(out/f"polar_{plane}.png",dpi=240,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


if __name__ == "__main__":
    print(f"k = {K:.6f}, R₀ = {R}, p = {P}, v = {V:.5f}, 1,5v = {W:.6f}")
    for plane in "EH":
        half,z,m = analyze(plane)
        print(f"{plane}: ширина {2*half:.6f}°, за нулями {2*z[0]:.6f}°")
        print("№   Нуль, °    Максимум, °    Амплітуда    Рівень, дБ")
        for i,(a,(b,c,db)) in enumerate(zip(z,m),1):
            print(f"{i:2}  {a:9.4f}   {b:10.4f}    {c:10.7f}    {db:8.3f}")
        plot(plane,Path.cwd())
