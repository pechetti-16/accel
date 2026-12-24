import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [l.split() for l in open("results/summary.txt").read().splitlines()[1:] if l.strip()]
med = {k: float(v) for k, v in rows}
order = ["o0", "scalar", "auto", "avx2", "avx2_omp"]
labels = {"o0": "-O0", "scalar": "-O2\nno SIMD", "auto": "-O3 native\n(auto-SIMD)",
          "avx2": "AVX2\nintrinsics", "avx2_omp": "AVX2 +\n8 threads"}
vals = [med[k] for k in order]
base = med["scalar"]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar([labels[k] for k in order], vals)
ax.set_yscale("log")
ax.set_ylabel("ms for 10,000 images (log scale)")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} ms\n{base / v:.1f}x",
            ha="center", va="bottom", fontsize=8)
ax.set_ylim(top=max(vals) * 3)
ax.set_title("INT8 MLP inference, i5-1235U (speedup vs -O2 no SIMD)")
fig.tight_layout()
fig.savefig("results/speedup.png", dpi=150)

data = {}
for r in csv.DictReader(open("results/thread_sweep.csv")):
    data.setdefault(r["schedule"], []).append((int(r["threads"]), float(r["median_ms"])))
fig, ax = plt.subplots(figsize=(6, 4))
for s, pts in data.items():
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=s)
ax.set_xlabel("threads")
ax.set_ylabel("ms for 10,000 images")
ax.set_title("Thread scaling (AVX2 kernel)")
ax.legend()
fig.tight_layout()
fig.savefig("results/thread_scaling.png", dpi=150)
print("saved results/speedup.png and results/thread_scaling.png")
