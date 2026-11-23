import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseButton

def OneClick(event):
    if event.button is MouseButton.RIGHT:
        print(f'{round(event.xdata)}{round(event.ydata)}')

def diode_model(vd):
    VD = np.array([-1, 0, 0.01, 0.1, 0.2, 0.4, 0.6, 0.7, 1])
    RD = np.array([1e5, 1e4, 1e3, 100, 50, 20, 10, 0.1, 0.01])
    return np.interp(vd, VD, RD)

V = np.arange(-5, 5, 0.01)
I = np.zeros(len(V))
for i in range(len(V)):
    v = V[i]
    r = diode_model(v)
    I[i] = v / r

fig, axe = plt.subplots()
fig.canvas.mpl_connect('button_press_event', OneClick)

axe.plot(V, I, label=f'Diode current')
axe.set_title(f'Diode characteristic')
axe.legend(loc='upper right')
axe.grid(True)
plt.show()
