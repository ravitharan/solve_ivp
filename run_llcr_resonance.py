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
R = 1
VDC = 40

INX_QR = 0
INX_Q0 = 1
INX_I  = 2
INX_IM = 3

FREQ = -RESONANT_FREQ / 2
if len(sys.argv) >= 2:
    FREQ = float(sys.argv[1])

if len(sys.argv) >= 3:
    R = float(sys.argv[2])

s_freq = RESONANT_FREQ + FREQ
s_period = 1 / s_freq


def system_model(t, y, v):
    '''
    states: qr, q0, i, im
    '''
    vm = R * (y[INX_I] - y[INX_IM]) + y[INX_Q0] / C0
    dqr_dt = y[INX_I]
    dq0_dt = y[INX_I] -y[INX_IM] - y[INX_Q0] / C0 / R0
    di_dt = (v - y[INX_QR] / Cr - vm) / Lr
    dim_dt = vm / Lm
    return [dqr_dt, dq0_dt, di_dt, dim_dt]

VM_LEFT = [0]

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
            diff = system_model(t, y, v)
            VM_LEFT.append(Lm * diff[INX_IM])

            ts.append(t)
            ys.append(y)
        v_sign *= -1
        v = v_sign * VDC
        t_switch += s_period / 2

    return ts, ys
print(f'RESONANT_FREQ = {RESONANT_FREQ:.2f} Hz')

t, y = run_solver(0, 16 * s_period, np.zeros(4))
t = np.asarray(t)
y = np.vstack(y).T
I_R = y[INX_I] - y[INX_IM]
VOUT = y[INX_Q0] / C0

fig, axe = plt.subplots()
fig.canvas.mpl_connect('button_press_event', OneClick)

axe.plot(t, I_R, label=f'I_R')
axe.plot(t, VOUT, label=f'VOUT')
axe.plot(t, VM_LEFT, label=f'VM_LEFT')
axe.set_title(f'LLCR circuit switch freq {s_freq:.1f}')
axe.legend(loc='upper right')
axe.grid(True)
plt.show()
