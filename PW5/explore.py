import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
N = d["N"].to_numpy()
E = d["E"].to_numpy()
fs = 1 / (t[1] - t[0])
print("fs =", fs, "Hz | samples =", len(t), "| duration =", t[-1], "s")

# --- Step 1: three channels, mm/s, shared time axis
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, name in zip(ax, [Z, N, E], ["Z", "N", "E"]):
    a.plot(t, x * 1000, lw=0.5)
    a.set_ylabel(f"{name} (mm/s)")
ax[-1].set_xlabel("time (s)")
fig.suptitle("Seismogram A: three channels")
plt.savefig("figures/fig1_channels.png", dpi=150)

# zoom on the first 60 s
q = t < 60
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, name in zip(ax, [Z, N, E], ["Z", "N", "E"]):
    a.plot(t[q], x[q] * 1000, lw=0.5)
    a.set_ylabel(f"{name} (mm/s)")
ax[-1].set_xlabel("time (s)")
fig.suptitle("First 60 s (before the earthquake)")
plt.savefig("figures/fig1_zoom60.png", dpi=150)

for name, x in zip(["Z", "N", "E"], [Z, N, E]):
    print(f"{name}: std first 60 s = {x[q].std()*1000:.5f} mm/s, max |x| whole record = {abs(x).max()*1000:.3f} mm/s")
# ---------- Step 2a: FFT of Z
X = np.fft.fft(Z)
f = np.fft.fftfreq(len(Z), d=1/fs)
amp = np.abs(X) / len(Z) * 2

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(amp, lw=0.5)
ax[0].set_xlabel("array index")
ax[0].set_ylabel("amplitude (m/s)")
ax[0].set_title("against index")
ax[1].plot(f, amp, lw=0.5)
ax[1].set_xlabel("frequency (Hz)")
ax[1].set_title("against fftfreq")
plt.tight_layout()
plt.savefig("figures/fig2a_fft_index_vs_freq.png", dpi=150)

# ---------- Step 2b: quiet part vs whole record (log-log, f > 0)
def spectrum(x):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1/fs)
    a = np.abs(X) / len(x) * 2
    p = f > 0
    return f[p], a[p]

f_all, a_all = spectrum(Z)
f_q, a_q = spectrum(Z[q])

plt.figure(figsize=(8, 5))
plt.loglog(f_all, a_all, lw=0.7, label="whole record")
plt.loglog(f_q, a_q, lw=0.7, label="first 60 s (quiet)")
plt.xlabel("frequency (Hz)")
plt.ylabel("amplitude (m/s)")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.title("Spectrum of Z")
plt.savefig("figures/fig2b_spectra.png", dpi=150)

print("quiet part: strongest at %.3f Hz" % f_q[np.argmax(a_q)])
print("whole record: strongest at %.3f Hz" % f_all[np.argmax(a_all)])
print("band (Hz)     quiet      whole     whole/quiet")
for lo, hi in [(0.02, 0.5), (0.5, 10), (10, 25), (25, 50)]:
    mq = (f_q >= lo) & (f_q < hi)
    ma = (f_all >= lo) & (f_all < hi)
    print(f"{lo:>5}-{hi:<5} {a_q[mq].mean():.2e}  {a_all[ma].mean():.2e}  {a_all[ma].mean()/a_q[mq].mean():8.1f}")
# ---------- Step 3a: round trip
back = np.fft.ifft(np.fft.fft(Z)).real
print("ifft(fft(Z)) equals Z:", np.allclose(back, Z))

# ---------- Step 3b: manual band-pass
def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1/fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real

A_LOW, B_HIGH = 0.5, 10.0
Zc = bandpass(Z, fs, A_LOW, B_HIGH)
Nc = bandpass(N, fs, A_LOW, B_HIGH)
Ec = bandpass(E, fs, A_LOW, B_HIGH)

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, raw, clean, name in zip(ax, [Z, N, E], [Zc, Nc, Ec], ["Z", "N", "E"]):
    a.plot(t, raw * 1000, lw=0.4, label="raw")
    a.plot(t, clean * 1000, lw=0.4, label="filtered 0.5-10 Hz")
    a.set_ylabel(f"{name} (mm/s)")
ax[0].legend(loc="upper right")
ax[-1].set_xlabel("time (s)")
plt.savefig("figures/fig3b_filtered.png", dpi=150)

print("first 60 s, std of Z raw      : %.5f mm/s" % (Z[q].std() * 1000))
print("first 60 s, std of Z filtered : %.5f mm/s" % (Zc[q].std() * 1000))
print("max |Z| raw / filtered        : %.3f / %.3f mm/s" % (abs(Z).max() * 1000, abs(Zc).max() * 1000))

# ---------- Step 3c: what was removed
removed = Z - Zc
fig, ax = plt.subplots(2, 1, figsize=(10, 6))
ax[0].plot(t, removed * 1000, lw=0.4)
ax[0].set_ylabel("Z - clean (mm/s)")
ax[0].set_xlabel("time (s), whole record")
ax[1].plot(t[q], removed[q] * 1000, lw=0.4)
ax[1].set_ylabel("Z - clean (mm/s)")
ax[1].set_xlabel("time (s), first 60 s")
plt.tight_layout()
plt.savefig("figures/fig3c_removed.png", dpi=150)
# ---------- Step 4: envelopes
def envelope(x, fs, seconds):
    w = int(seconds * fs)
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

H = np.sqrt(Nc**2 + Ec**2)            # total horizontal motion (filtered)
env_z = envelope(Zc, fs, 0.5)
env_h = envelope(H, fs, 0.5)

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
ax[0].plot(t, Zc * 1000, lw=0.3, color="gray", label="Z filtered")
ax[0].plot(t, env_z * 1000, lw=1.2, color="C3", label="envelope, 0.5 s")
ax[0].set_ylabel("Z (mm/s)")
ax[0].legend(loc="upper right")
ax[1].plot(t, H * 1000, lw=0.3, color="gray", label="horizontal filtered")
ax[1].plot(t, env_h * 1000, lw=1.2, color="C3", label="envelope, 0.5 s")
ax[1].set_ylabel("horizontal (mm/s)")
ax[1].set_xlabel("time (s)")
ax[1].legend(loc="upper right")
plt.savefig("figures/fig4_envelopes.png", dpi=150)

# three window lengths on Z, zoom on the arrivals
plt.figure(figsize=(10, 4))
for sec in [0.05, 0.5, 5.0]:
    e = envelope(Zc, fs, sec)
    plt.plot(t, e * 1000, lw=0.9, label=f"window {sec} s")
    print(f"window {sec:>4} s: max envelope of Z = {e.max()*1000:.3f} mm/s")
plt.xlim(95, 200)
plt.xlabel("time (s)")
plt.ylabel("envelope of Z (mm/s)")
plt.legend()
plt.savefig("figures/fig4_windows.png", dpi=150)
print("max envelope: Z %.3f mm/s, horizontal %.3f mm/s" % (env_z.max()*1000, env_h.max()*1000))
# ---------- Step 5: arrival times (start of the shaking, not the maximum)
from scipy.signal import find_peaks

level_p = 0.05 * env_z.max()
tP = t[np.argmax(env_z > level_p)]

level_s = 0.10 * env_h.max()
tS = t[np.argmax((env_h > level_s) & (t > tP + 2.0))]

peaks, _ = find_peaks(env_h, prominence=0.1 * env_h.max(), distance=int(2 * fs))
t_max = t[peaks[np.argmax(env_h[peaks])]]

print("P level: %.4f mm/s, S level: %.4f mm/s" % (level_p * 1000, level_s * 1000))
print("tP = %.2f s" % tP)
print("tS = %.2f s" % tS)
print("peaks of horizontal envelope at:", np.round(t[peaks], 1))
print("time of the maximum of horizontal envelope: %.2f s (%.2f s after tS)" % (t_max, t_max - tS))

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, name in zip(ax, [Z, N, E], ["Z", "N", "E"]):
    a.plot(t, x * 1000, lw=0.4, color="gray")
    a.axvline(tP, color="C0", lw=1.5, label=f"tP = {tP:.2f} s")
    a.axvline(tS, color="C3", lw=1.5, label=f"tS = {tS:.2f} s")
    a.axvline(t_max, color="C2", lw=1.5, ls="--", label=f"max of horizontal envelope = {t_max:.2f} s")
    a.set_ylabel(f"{name} (mm/s)")
ax[0].legend(loc="upper right", fontsize=8)
ax[-1].set_xlabel("time (s)")
plt.savefig("figures/fig5_arrivals.png", dpi=150)
# ---------- Step 6: distance
vP, vS = 6.2, 3.6
K = 1 / (1 / vS - 1 / vP)            # km per second of (tS - tP)
dt = tS - tP
R = dt * K
R_1s = (dt + 1.0) * K
t0 = tP - R / vP

print("tS - tP = %.2f s" % dt)
print("K = %.3f km/s" % K)
print("R = %.1f km" % R)
print("a 1 s error in tS changes R by %.1f km (%.1f %%)" % (R_1s - R, 100 * (R_1s - R) / R))
print("origin time from P: %.2f s | from S: %.2f s" % (t0, tS - R / vS))

# ---------- Step 7: spectrogram of the raw Z channel
from scipy.signal import spectrogram

fz, tz, Sz = spectrogram(Z, fs=fs, nperseg=256)
m = fz <= 10
db = 10 * np.log10(Sz[m])
plt.figure(figsize=(10, 4.5))
plt.pcolormesh(tz, fz[m], db, shading="auto", vmin=db.max() - 100)
plt.colorbar(label="power (dB)")
plt.axvline(tP, color="w", ls="--", lw=0.8)
plt.axvline(tS, color="w", ls="--", lw=0.8)
plt.xlabel("time (s)")
plt.ylabel("frequency (Hz)")
plt.title("Spectrogram of Z (raw), dashed: tP and tS")
plt.savefig("figures/fig7_spectrogram.png", dpi=150)
# ---------- Step 8: magnitude
PGV = np.sqrt(N**2 + E**2).max() * 100          # raw record, m/s -> cm/s
M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55
print("PGV = %.4f cm/s" % PGV)
print("M   = %.2f" % M)

# check your reasoning: the same quake recorded twice as far away
# (its PGV would be half as large, because amplitude falls like 1/R)
M_ignoring_R_near = (np.log10(PGV) + 1.0) / 0.55
M_ignoring_R_far  = (np.log10(PGV / 2) + 1.0) / 0.55
M_with_R_far      = (np.log10(PGV / 2) + np.log10(2 * R) + 1.0) / 0.55
print("ignoring R, at distance R   : M = %.2f" % M_ignoring_R_near)
print("ignoring R, at distance 2R  : M = %.2f" % M_ignoring_R_far)
print("with the R term, at 2R      : M = %.2f" % M_with_R_far)