import os

import pandas as pd

events = pd.read_csv("results/events.csv")

lines = []
for _, r in events.iterrows():
    lines.append(
        f"Record {r['record']}: P arrived at {r['tP_s']:.2f} s and S at {r['tS_s']:.2f} s, "
        f"so the earthquake was {r['R_km']:.1f} km away and happened at about {r['origin_s']:.1f} s. "
        f"Peak ground velocity {r['PGV_cm_s']:.3f} cm/s, magnitude {r['M']:.2f}."
    )

closer = events.loc[events["R_km"].idxmin(), "record"]
stronger = events.loc[events["M"].idxmax(), "record"]
lines.append("")
lines.append(f"The closer earthquake is in {closer}; the stronger one is in {stronger}.")

os.makedirs("results", exist_ok=True)
with open("results/report.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))