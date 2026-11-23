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
INX_Q0 = 1
INX_I  = 2
INX_IM = 3

FREQ = -RESONANT_FREQ / 2
if len(sys.argv) >= 2:
    FREQ = float(sys.argv[1])

s_freq = RESONANT_FREQ + FREQ
s_period = 1 / s_freq

def diode_model(vd):
    VD = np.array([-1, 0, 0.01, 0.1, 0.2, 0.4, 0.6, 0.7, 1])
    RD = np.array([1e5, 1e4, 1e3, 100, 50, 20, 10, 0.1, 0.01])
    return np.interp(vd, VD, RD)

def system_model(t, y, v, rd):
    '''
    states: qr, q0, i, im
    '''
    id = abs(y[INX_I] - y[INX_IM])
    vm = id * rd + y[INX_Q0] / C0
    dqr_dt = y[INX_I]
    dq0_dt = id - y[INX_Q0] / C0 / R0
    di_dt = (v - y[INX_QR] / Cr - vm) / Lr
    dim_dt = vm / Lm
    return [dqr_dt, dq0_dt, di_dt, dim_dt]

V = [VDC]

def run_solver(t0, tf, y0):

    t_switch = s_period / 2

    ts = [t0]
    ys = [y0]

    t = t0
    y = y0
    sol_ivp.step.h_abs = 1e-4
    sol_ivp.max_step = 1e-3
    sol_ivp.max_diff = 1e-3
    v_sign = 1
    v = v_sign * VDC
    rd = 0

    while t < tf:
        sol_ivp.step.tf = t_switch
        while t < t_switch:
            vd = abs(y[INX_I] - y[INX_IM]) * rd
            rd = diode_model(vd)
            sol_ivp.args = (v, rd)
            t, y = sol_ivp.step(system_model, t, y)

            ts.append(t)
            ys.append(y)
            V.append(v)
        v_sign *= -1
        v = v_sign * VDC
        t_switch += s_period / 2

    return ts, ys
print(f'RESONANT_FREQ = {RESONANT_FREQ:.2f} Hz')

t, y = run_solver(0, 4 * s_period, np.zeros(4))
t = np.asarray(t)
y = np.vstack(y).T
I_D = y[INX_I] - y[INX_IM]
VOUT = y[INX_Q0] / C0

fig, axe = plt.subplots()
fig.canvas.mpl_connect('button_press_event', OneClick)

axe.plot(t, I_D, label=f'I_D')
axe.plot(t, VOUT, label=f'VOUT')
axe.plot(t, V, label=f'switch voltage')
axe.set_title(f'LLC resonance circuit switch freq {s_freq:.1f}')
axe.legend(loc='upper right')
axe.grid(True)
plt.show()
