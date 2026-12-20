import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import streamlit as st

df = pd.read_csv('https://raw.githubusercontent.com/Kealerator/SovMatFysProjekti/main/data/Linear%20Acceleration.csv')
t = df['Time (s)']
z = df['Linear Acceleration z (m/s^2)']

st.title('Askeleet')

# suodatus
fs = len(t) / (t.iloc[-1] - t.iloc[0])
b, a = butter(3, 2.5 / (fs / 2), btype='low')
z_suod = filtfilt(b, a, z)

# askeleet suodatetusta datasta (nollan ylitykset / 2)
jaksot = 0
for i in range(len(z_suod) - 1):
    if z_suod[i] / z_suod[i + 1] < 0:
        jaksot = jaksot + 1
askeleet = jaksot / 2

# askeleet fourierilla
N = len(z)
F = np.fft.fft(z, N)
psd = F * np.conj(F) / N
freq = np.fft.fftfreq(N, 1 / fs)
L = np.arange(1, N // 2)
f_max = freq[L][psd[L] == np.max(psd[L])][0]
askeleet_fourier = f_max * (t.iloc[-1] - t.iloc[0])

st.write('Askelmäärä suodatetusta datasta:', askeleet)
st.write('Askelmäärä fourier:', askeleet_fourier)

# matka gps:stä
gps = pd.read_csv('https://raw.githubusercontent.com/Kealerator/SovMatFysProjekti/main/data/Location.csv')
lat = np.radians(gps['Latitude (°)'])
lon = np.radians(gps['Longitude (°)'])
a = np.sin(lat.diff() / 2)**2 + np.cos(lat.shift()) * np.cos(lat) * np.sin(lon.diff() / 2)**2
matka = (2 * 6371000 * np.arcsin(np.sqrt(a))).sum()

st.write('Matka:', matka, 'm')
st.write('Keskinopeus:', matka / (gps['Time (s)'].iloc[-1] - gps['Time (s)'].iloc[0]), 'm/s')
st.write('Askelpituus:', matka / askeleet, 'm')

fig, ax = plt.subplots()
ax.plot(t, z_suod)
ax.set_xlabel('t')
ax.set_ylabel('z')
st.pyplot(fig)
