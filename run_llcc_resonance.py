import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseButton
import sol_ivp
import sys

def OneClick(event):
    if event.button is MouseButton.RIGHT:
        print(f'{round(event.xdata)}{round(event.ydata)}')


MAX_RD_RATE = 1e5 # Ohm per sec

Cr = 1.13e-6
Lr = 2.25e-6
RESONANT_FREQ = 1 / (2 * np.pi * np.sqrt(Lr * Cr))
Lm = 11.93e-6
C1 = 1e-5
C2 = 1e-5
R0 = 50
VDC = 40

INX_QR = 0
INX_Q1 = 1
INX_Q2 = 2
INX_I  = 3
INX_IM = 4

FREQ = -RESONANT_FREQ / 2
if len(sys.argv) >= 2:
    FREQ = float(sys.argv[1])

if len(sys.argv) >= 3:
    R0 = float(sys.argv[2])

s_freq = RESONANT_FREQ + FREQ
s_period = 1 / s_freq

def diode_model(vd):
    VD = np.array([-1, 0, 0.01, 0.1, 0.2, 0.4, 0.6, 0.7, 1])
    RD = np.array([1e5, 1e4, 1e3, 100, 50, 20, 10, 0.1, 0.01])
    return np.interp(vd, VD, RD)

def system_model(t, y, v, Rd):
    '''
    states: qr, q1, q2, i, im
    '''
    id = (y[INX_Q1] / C1  - y[INX_Q2] / C2) / Rd 
    i1 = y[INX_I] - y[INX_IM] - id
    i2 = id - y[INX_Q2] / C2 / R0
    dqr_dt = y[INX_I]
    dq1_dt = i1
    dq2_dt = i2
    di_dt = (v - y[INX_QR] / Cr - y[INX_Q1] / C1) / Lr
    dim_dt = y[INX_Q1] / C1 / Lm
    return [dqr_dt, dq1_dt, dq2_dt, di_dt, dim_dt]


RD = [0.01]
VD = [0]
ID = [0]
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
    rd = diode_model(1.0)
    last_t = 0

    while t < tf:
        sol_ivp.step.tf = t_switch
        print(f'v {v}')
        while t < t_switch:
            sol_ivp.args = (v, rd)
            t, y = sol_ivp.step(system_model, t, y)

            vd = abs(y[INX_Q1] / C1) - y[INX_Q2] / C2
            rd_new = diode_model(vd)
            rd_diff = rd_new - rd
            t_diff = t - last_t
            rd_rate = rd_diff / t_diff
            if abs(rd_rate) > MAX_RD_RATE:
                rd += MAX_RD_RATE * t_diff * np.sign(rd_diff)
            else:
                rd = rd_new
            last_t = t

            id = (y[INX_Q1] / C1  - y[INX_Q2] / C2) / rd 
            RD.append(rd)
            VD.append(vd)
            ID.append(id)

            ts.append(t)
            ys.append(y)
        v_sign *= -1
        v = v_sign * VDC
        t_switch += s_period / 2

    return ts, ys
print(f'RESONANT_FREQ = {RESONANT_FREQ:.2f} Hz')

t, y = run_solver(0, 16 * s_period, np.zeros(5))
t = np.asarray(t)
y = np.vstack(y).T
v_out = y[INX_Q2] / C2

fig, axe = plt.subplots()
fig.canvas.mpl_connect('button_press_event', OneClick)

axe.plot(t, v_out, label=f'v_out')
axe.plot(t, VD, label=f'diode voltage')
axe.plot(t, ID, label=f'diode current')
axe.plot(t, RD, label=f'diode resistance')
axe.set_title(f'LLC circuit switch freq {s_freq:.1f}')
axe.legend(loc='upper right')
axe.grid(True)
plt.show()
