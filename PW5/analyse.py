import os

import numpy as np
import pandas as pd

VP, VS = 6.2, 3.6          # km/s
BAND = (0.5, 10.0)         # Hz, band-pass
ENV_WINDOW = 0.5           # s
P_FRACTION = 0.05          # P: first time Z envelope > 5 % of its max
S_FRACTION = 0.10          # S: first time horizontal envelope > 10 % of its max


def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x, fs, seconds):
    w = int(seconds * fs)
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def analyse(csv_file):
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    Z = d["Z"].to_numpy()
    N = d["N"].to_numpy()
    E = d["E"].to_numpy()
    fs = 1 / (t[1] - t[0])

    a, b = BAND
    Zc = bandpass(Z, fs, a, b)
    Nc = bandpass(N, fs, a, b)
    Ec = bandpass(E, fs, a, b)

    env_z = envelope(Zc, fs, ENV_WINDOW)
    env_h = envelope(np.sqrt(Nc**2 + Ec**2), fs, ENV_WINDOW)

    tP = t[np.argmax(env_z > P_FRACTION * env_z.max())]
    tS = t[np.argmax((env_h > S_FRACTION * env_h.max()) & (t > tP + 2.0))]

    R = (tS - tP) / (1 / VS - 1 / VP)
    origin = tP - R / VP

    PGV = np.sqrt(N**2 + E**2).max() * 100          # raw record, m/s -> cm/s
    M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

    return {
        "record": os.path.basename(csv_file),
        "tP_s": tP,
        "tS_s": tS,
        "R_km": R,
        "origin_s": origin,
        "PGV_cm_s": PGV,
        "M": M,
    }


if __name__ == "__main__":
    files = ["data/seismogram_A.csv", "data/seismogram_B.csv"]
    table = pd.DataFrame([analyse(f) for f in files])
    os.makedirs("results", exist_ok=True)
    table.round(4).to_csv("results/events.csv", index=False)
    print(table.round(3).to_string(index=False))