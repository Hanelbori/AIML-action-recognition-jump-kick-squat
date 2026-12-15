# scripts/analyze_views.py
# 학습 영상(클래스별)과 테스트 영상의 촬영 방향 비교
#   python scripts/analyze_views.py
# 출력: results/view_analysis.csv, results/view_analysis.png
#
# view_deg: 골반 좌우선이 화면과 이루는 각도 (0° = 정면, 클수록 측면)
#           MediaPipe 깊이 추정 특성상 실제 측면도 40~60° 정도로 나옴

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_record, view_angle  # noqa: E402

RESULT_DIR = ROOT / "results"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = ROOT / "data" / "dataset"
    path = ds / "records_v2.pkl" if (ds / "records_v2.pkl").exists() else ds / "records.pkl"
    print(f"사용 데이터: {path.name}")
    with open(path, "rb") as f:
        records = pickle.load(f)
    rows = []
    for r in records:
        v = view_angle(r["world"])
        rows.append({"set": "train" if r.get("added_in", "v1") == "v1" else "train_v2",
                     "class": r["class"], "video": r["name"],
                     "view_deg": round(float(np.median(v)), 1),
                     "view_p10": round(float(np.percentile(v, 10)), 1),
                     "view_p90": round(float(np.percentile(v, 90)), 1)})
    for p in sorted((ROOT / "data" / "test_keypoints").glob("*.npz")):
        r = load_record(p)
        v = view_angle(r["world"])
        rows.append({"set": "test", "class": "(all)", "video": p.stem,
                     "view_deg": round(float(np.median(v)), 1),
                     "view_p10": round(float(np.percentile(v, 10)), 1),
                     "view_p90": round(float(np.percentile(v, 90)), 1)})

    df = pd.DataFrame(rows)
    RESULT_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULT_DIR / "view_analysis.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print("\n클래스별 촬영 방향 (중앙값)")
    print(df[df["set"] != "test"].groupby(["class", "set"])["view_deg"].describe()[
        ["count", "min", "50%", "max"]])

    classes = sorted(df.loc[df["set"] != "test", "class"].unique())
    colors = ["#2878e6", "#3caf50", "#ff8c00", "#a050aa"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, c in enumerate(classes):
        d = df[(df["set"] != "test") & (df["class"] == c)]
        new = d["set"] == "train_v2"
        ax.scatter(d.loc[~new, "view_deg"], [i] * (~new).sum(), s=80, color=colors[i % 4], zorder=3)
        ax.scatter(d.loc[new, "view_deg"], [i] * new.sum(), s=110, facecolors="none",
                   edgecolors=colors[i % 4], linewidths=2, zorder=3,
                   label="added in v2" if (i == 0 or new.any()) and new.any() else None)
        ax.hlines([i] * len(d), d["view_p10"], d["view_p90"], color=colors[i % 4], alpha=0.4)
    d = df[df["set"] == "test"]
    for _, r in d.iterrows():
        ax.axvline(r["view_deg"], color="red", ls="--", lw=1)
        ax.text(r["view_deg"], len(classes) - 0.4, r["video"], color="red",
                ha="center", fontsize=9)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([f"train: {c}" for c in classes])
    ax.set_xlim(0, 90)
    if (df["set"] == "train_v2").any():
        ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(-0.6, len(classes) - 0.2)
    ax.set_xlabel("body angle to camera (deg)   0 = front  ->  larger = side")
    ax.set_title("Camera view per training video (dot = median, line = 10-90%) vs test videos (red)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "view_analysis.png", dpi=200)
    plt.close()
    print(f"\n저장: {RESULT_DIR / 'view_analysis.png'}")


if __name__ == "__main__":
    main()
