import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseButton
import sol_ivp
import sys

def OneClick(event):
    if event.button is MouseButton.RIGHT:
        print(f'{round(event.xdata)}{round(event.ydata)}')


Cr = 1.13e-6
Lr = 2.25e-6
RESONANT_FREQ = 1 / (2 * np.pi * np.sqrt(Lr * Cr))
Lm = 11.93e-6
C0 = 1e-5
R0 = 50
VDC = 40

INX_QR = 0
INX_I  = 1
INX_IM = 2

FREQ = -RESONANT_FREQ / 2
if len(sys.argv) >= 2:
    FREQ = float(sys.argv[1])

if len(sys.argv) >= 3:
    R0 = float(sys.argv[2])

s_freq = RESONANT_FREQ + FREQ
s_period = 1 / s_freq

def system_model(t, y, v):
    '''
    states: qr, i, im
    '''
    vr = R0 * (y[INX_I] - y[INX_IM])
    dqr_dt = y[INX_I]
    di_dt = (v - y[INX_QR] / Cr - vr) / Lr
    dim_dt = vr / Lm
    return [dqr_dt, di_dt, dim_dt]

def run_solver(t0, tf, y0):

    t_switch = s_period / 2

    ts = [t0]
    ys = [y0]

    t = t0
    y = y0
    sol_ivp.step.h_abs = 1e-4
    sol_ivp.max_step = 1e-3
    sol_ivp.max_diff = 1e-2
    v_sign = 1
    v = v_sign * VDC

    while t < tf:
        sol_ivp.step.tf = t_switch
        while t < t_switch:
            sol_ivp.args = (v,)
            t, y = sol_ivp.step(system_model, t, y)

            ts.append(t)
            ys.append(y)
        v_sign *= -1
        v = v_sign * VDC
        t_switch += s_period / 2

    return ts, ys
print(f'RESONANT_FREQ = {RESONANT_FREQ:.2f} Hz')

t, y = run_solver(0, 64 * s_period, np.zeros(3))
t = np.asarray(t)
y = np.vstack(y).T
VR = R0 * (y[INX_I] - y[INX_IM])

fig, axe = plt.subplots()
fig.canvas.mpl_connect('button_press_event', OneClick)

axe.plot(t, VR, label=f'Vr')
axe.set_title(f'LCR circuit switch freq {s_freq:.1f}')
axe.legend(loc='upper right')
axe.grid(True)
plt.show()
