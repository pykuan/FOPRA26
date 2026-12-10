import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, ticker
from iminuit import Minuit
from iminuit.cost import LeastSquares
import glob

# constants and correction factor
e = 1.6e-19
# please make sure that these sampling timescales are correct for your measured data
sampling1 = 0.1e-9 # sampling when 1 channel active, i.e for gain measurements
sampling2 = 0.1e-9 # sampling when 2 or more channels active, i.e for light yield measurement
preamp = 7.08
diff_mod = 3.98
diff_rec = 3.98
atten = 2
R = 50
corr_fact1 = (-1)*atten/(preamp*diff_mod*diff_rec*R)
corr_fact2 = (-1)*atten/(preamp*diff_mod*diff_rec*R)

G = 165485.4531520768 #from 01_gain
Eγ = 6.626*10**-34*3*10**8/(400*10**-9) #J
E_array = []

files = (
    glob.glob('KXZ_Fopra/KXZ_Fopra/andere_Gruppe/muon_meas_(andereGruppe)/*.csv')
  + glob.glob('KXZ_Fopra/KXZ_Fopra/andere_Gruppe/myon messung_(andereGruppe)/myon messung_01.csv')
  + glob.glob('KXZ_Fopra/KXZ_Fopra/andere_Gruppe/myonen_iss/*.csv')
  + glob.glob('KXZ_Fopra/KXZ_Fopra/Muon/*.csv')
)

for filename in files:
    voltage_1 = np.loadtxt(filename, delimiter=',', skiprows=2)[:, 1] *10**-3 #mV->V
    voltage_2 = np.loadtxt(filename, delimiter=',', skiprows=2)[:, 2] *10**-3 #mV->V
    time = np.loadtxt(filename, delimiter=',', skiprows=2)[:, 0] *10**-9 #ns->s

    pedestal_1 = np.mean(voltage_1[:50])
    voltage_1 = voltage_1 - pedestal_1
    pedestal_2 = np.mean(voltage_2[:50])
    voltage_2 = voltage_2 - pedestal_2
        
    voltage_1 = voltage_1[704:1304]
    voltage_2 = voltage_2[704:1304]
    time = time[704:1304]

    # plt.plot(time, voltage_1)
    # plt.plot(time, voltage_2)
    # plt.show()
    # plt.close()
    
    Q1 = np.trapezoid(voltage_1, time)*corr_fact2 #C
    Q2 = np.trapezoid(voltage_2, time)*corr_fact2 #C
    Q = np.mean([Q1, Q2])
    Nγ = (Q/e)/G
    E = Nγ*Eγ/e
    # print(E)
    if (E==np.inf):
        continue
    E_array.append(E)

def landau_pdf(x, A, mpv, sigma):
    t = (x - mpv) / sigma
    return A*np.exp(-0.5 * (t + np.exp(-t))) / sigma

counts, edges = np.histogram(E_array, 20)
centres = 0.5*(edges[1:] + edges[:-1])

mask = counts > 0   
x, y = centres[mask], counts[mask]
err = np.sqrt(y)                 
A0 = y.max()
mpv0 = x[np.argmax(y)]
sigma0 = (x.max() - x.min()) / 5

least_squares = LeastSquares(x, y, err, landau_pdf)
m = Minuit(least_squares, A=A0, mpv=mpv0, sigma=sigma0)
m.limits = [(0, None), (0, None), (0, None)]
m.migrad()
m.hesse()
xaxis = np.linspace(centres.min(), centres.max(), 1000)
plt.plot(xaxis, landau_pdf(xaxis, *m.values), linewidth=1, label='fit')  
fit_info = [f"$\\chi^2$ / $n_\\mathrm{{dof}}$ = {m.fval:.1f} / {len(time) - m.nfit}"]
for p1, v1, e1 in zip(m.parameters, m.values, m.errors):
    fit_info.append(f"{p1} = ${abs(v1):.6f}$")# \\pm {e1:.6f}$
plt.legend(title="\n".join(fit_info))

plt.hist(E_array, 20, label='data')
plt.xlabel('Energy loss (eV)')
plt.ylabel('Counts')
plt.grid(color="k",linestyle="--",linewidth="0.5",alpha=0.4)
plt.savefig('03_energy_landau.png')
plt.show()
plt.close()