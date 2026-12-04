import matplotlib.pyplot as plt
import matplotlib
from matplotlib.backend_bases import MouseButton
import numpy as np
import struct
import sys

def onclick(event):
    if event.button is MouseButton.RIGHT:
        print (f'{round(event.xdata)} {round(event.ydata)}')

def load_mpy_file(mpy_file):
    descr_offset = 10
    pad_len_size = 2
    with open(mpy_file, "r+b") as f:
        f.seek(descr_offset)
        read_char = ''
        while (read_char != b'}'):
            read_char = f.read(1)
        pad_pos = f.tell()
        pad_len_data = f.read(pad_len_size)
        (pad_len,) = struct.unpack('<h', pad_len_data)
        info_in_pad = f.read(pad_len)

        f.seek(pad_pos)
        for i in range(pad_len + pad_len_size):
            f.write(b' ')

        f.seek(0)
        A = np.load(f)

        f.seek(pad_pos)
        f.write(pad_len_data)
        f.write(info_in_pad)
    return info_in_pad, A

data_file = sys.argv[1]

info, A = load_mpy_file(data_file)

signals = eval(info)

B = np.transpose(A)

fig, axe = plt.subplots()
fig.canvas.mpl_connect('button_press_event', onclick)

for i in range(1, len(B)):
    axe.plot(B[0], B[i], label=f'{signals[i]}', marker='')
axe.legend(loc='upper right')
axe.set_title('plot')
axe.grid(True)
plt.show()
