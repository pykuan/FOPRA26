import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, ticker
import glob
from scipy.optimize import curve_fit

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

def gaussian(x, a, mu, sigma):
    return a * np.exp(-(x - mu)**2 / (2 * sigma**2))

def fit_histogram(G_1pe):
    nbins = 40
    count, edges = np.histogram(G_1pe, nbins)
    bincentres = 0.5 * (edges[1:] + edges[:-1])
    
    mask = count > 0
    x, y = bincentres[mask], count[mask]
    sigma = np.sqrt(y)

    A0 = y.max()
    mu0 = x[np.argmax(y)]
    sig0 = (x.max()-x.min())/10  

    params, cov = curve_fit(
    gaussian, x, y, p0=[A0, mu0, sig0],
    sigma=sigma, absolute_sigma=True
    )
    A, mu, sigma = params
    return A, mu, sigma, edges, count

Vbias_ = np.arange(54, 60)
Vbias = Vbias_+0.3
μG = []
σG = []
for V in Vbias_:
    print(f'proccessing {V+0.3}')

    files_1pe = glob.glob(f'KXZ_Fopra/KXZ_Fopra/{V}_3_1pe/*.csv')
    files_2pe = glob.glob(f'KXZ_Fopra/KXZ_Fopra/{V}_3_2pe/*.csv')

    G_1pe = []
    G_2pe = []

    for filename in files_1pe:
        # print(f'>>{filename}')
        
        voltage = np.loadtxt(filename, delimiter=',', skiprows=2)[:, 1] *10**-3 #mV->V
        time = np.loadtxt(filename, delimiter=',', skiprows=2)[:, 0] *10**-9 #ns->s
        pedestal = np.mean(voltage[:50])
        voltage = voltage - pedestal
        
        # if (V==54):
        #     plt.plot(time, voltage)
        #     plt.xlabel('Time (s)')
        #     plt.ylabel('Voltage (V)')
        #     plt.title('Waveform without region of interests')
        #     plt.show()
        #     plt.close()
        
        voltage = voltage[704:1304]
        time = time[704:1304]
        
        # if (V==54):
        #     plt.plot(time, voltage)
        #     plt.xlabel('Time (s)')
        #     plt.ylabel('Voltage (V)')
        #     plt.title('Waveform with region of interests')
        #     plt.show()
        #     plt.close()
        
        Q = np.trapezoid(voltage, time)*corr_fact1 #C
        G = np.abs(Q/e)
        if (G == np.inf): 
            print(f'>>{filename} has inf value')
            continue
        G_1pe.append(G)
        
    for filename in files_2pe:
        
        
        voltage = np.loadtxt(filename, delimiter=',', skiprows=2)[:, 1] *10**-3 #mV->V
        time = np.loadtxt(filename, delimiter=',', skiprows=2)[:, 0] *10**-9 #ns->s
        pedestal = np.mean(voltage[:50])
        voltage = voltage - pedestal
        
        voltage = voltage[704:1304]
        time = time[704:1304]
        
        # plt.plot(time, voltage)
        # plt.show()
        # plt.close()

        Q = np.trapezoid(voltage, time)*corr_fact1 #C
        G = np.abs(Q/e)
        if (G == np.inf): 
            print(f'>>{filename} has inf value')
            continue
        G_2pe.append(G)

    A1 = fit_histogram(G_1pe)[0]
    mu1 = fit_histogram(G_1pe)[1]
    sigma1 = fit_histogram(G_1pe)[2]
    edges1 = fit_histogram(G_1pe)[3]
    count1 = fit_histogram(G_1pe)[4]
    
    A2 = fit_histogram(G_2pe)[0]
    mu2 = fit_histogram(G_2pe)[1]
    sigma2 = fit_histogram(G_2pe)[2]
    edges2 = fit_histogram(G_2pe)[3]
    count2 = fit_histogram(G_2pe)[4]
    
    μG_1pe = mu1
    μG_2pe = mu2
    σG_1pe = sigma1
    σG_2pe = sigma2
    dμG = μG_2pe-μG_1pe
    μG.append(dμG)
    σG.append(np.sqrt(σG_1pe**2+σG_2pe**2)) #SD after the subtraction

    plt.step(edges1[:-1], count1, where="post", label = '1 p.e.', color="tab:blue", linewidth=1)
    x_fit1 = np.linspace(edges1[0], edges1[-1], 400)
    plt.plot(x_fit1, gaussian(x_fit1, A1, mu1, sigma1), label="Gaussian fit 1 p.e.")

    plt.step(edges2[:-1], count2, where="post", label = '2 p.e.', color="tab:orange", linewidth=1)
    x_fit2 = np.linspace(edges2[0], edges2[-1], 400)
    plt.plot(x_fit2, gaussian(x_fit2, A2, mu2, sigma2), label="Gaussian fit 2 p.e.")

    plt.xlabel('Gain')
    plt.ylabel('Counts')
    plt.title(f'Vbias = {V+0.3}V')
    plt.legend()
    plt.savefig(f'01_{V}_3_gain.png')
    plt.show()
    plt.close()

coef = np.polyfit(Vbias, μG, 1)
p = np.poly1d(coef)

plt.plot(Vbias, p(Vbias), label='fit')
plt.errorbar(Vbias, μG, yerr=σG, fmt='o', label='data')
plt.grid(color="k",linestyle="--",linewidth="0.5",alpha=0.4)
plt.xlabel('Vbias (V)')
plt.ylabel('Gain')
plt.legend()
plt.savefig(f'01_Vbias_gain.png')
plt.show()
plt.close()
print(f'Vbd={-coef[1]/coef[0]}V')

print(p(57.3))