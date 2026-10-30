import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseButton
import sol_ivp

def OneClick(event):
    if event.button is MouseButton.RIGHT:
        print(f'{round(event.xdata)}{round(event.ydata)}')


C = 1e-5
R = 1000
V = 10
ω = 2 * np.pi * 50

def diode_model(vd):
    VD = np.array([-1, 0, 0.01, 0.1, 0.2, 0.4, 0.6, 0.7, 1])
    RD = np.array([1e5, 1e4, 1e3, 100, 50, 20, 10, 0.1, 0.01])
    return np.interp(vd, VD, RD)

def rect_model(t, y, v, rd):
    '''
    state: q
    '''
    i = abs(v) / rd - y[0] / C / R
    dq_dt = i
    return [dq_dt]

def run_solver(t0, tf, y0):

    ts = [t0]
    ys = [y0]

    t = t0
    y = y0
    sol_ivp.step.tf = tf
    sol_ivp.step.h_abs = 1e-6
    sol_ivp.max_step = 1e-6
    sol_ivp.max_diff = 1e-8

    while t < tf:
        v = V * np.sin(ω * t)
        vd = abs(v) - y[0] / C
        rd = diode_model(vd)
        sol_ivp.args = (v, rd)
        t, y = sol_ivp.step(rect_model, t, y)
        ts.append(t)
        ys.append(y)

    return ts, ys

t, y = run_solver(0, 0.16, np.asarray([0]))
t = np.asarray(t)
v_ac = V * np.sin(ω * t)
y = np.vstack(y).T
vout = y[0] / C

fig, axe = plt.subplots()
fig.canvas.mpl_connect('button_press_event', OneClick)

axe.plot(t, vout, label=f'vout')
axe.plot(t, v_ac, label=f'v_ac')
axe.set_title(f'half rectifier')
axe.legend(loc='upper right')
axe.grid(True)
plt.show()
