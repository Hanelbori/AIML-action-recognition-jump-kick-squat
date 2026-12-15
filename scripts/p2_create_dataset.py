# scripts/p2_create_dataset.py
# data/raw_keypoints/<클래스>/*.npz → data/dataset/records.pkl          (데이터셋 v1, 기본)
# + data/raw_keypoints_extra/<클래스>/*.npz → data/dataset/records_v2.pkl (--version v2)
#
#   python scripts/p2_create_dataset.py              # v1: 영상 15개 (E0~E8)
#   python scripts/p2_create_dataset.py --version v2 # v2: v1 + 추가 영상 (E9~)
#
# 윈도우는 여기서 만들지 않고, 영상 단위 기록만 저장합니다.
# 실험마다 전처리/특징이 달라지므로 윈도우는 p3에서 실험 설정에 맞춰 만듭니다.
# 출력:
#   data/dataset/records.pkl   영상별 키포인트 + 라벨
#   data/dataset/labels.json   클래스 이름 → 번호
#   results/dataset_summary.csv  보고서 데이터셋 표용 (영상별 fps, 길이, 검출률, 윈도우 수)

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_record, windows_for_record  # noqa: E402

INPUT_DIR = ROOT / "data" / "raw_keypoints"
EXTRA_DIR = ROOT / "data" / "raw_keypoints_extra"
OUTPUT_DIR = ROOT / "data" / "dataset"
RESULT_DIR = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v1", "v2"], default="v1")
    args = ap.parse_args()
    v2 = args.version == "v2"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    if len(class_dirs) < 3:
        raise RuntimeError(f"클래스 폴더가 3개 이상 필요합니다: {INPUT_DIR}")
    labels = {d.name: i for i, d in enumerate(class_dirs)}

    records, rows = [], []
    for d in class_dirs:
        paths = sorted(d.glob("*.npz"))
        extra = sorted((EXTRA_DIR / d.name).glob("*.npz")) if v2 else []
        paths += extra
        if len(paths) < 5:
            print(f"[경고] {d.name}: 영상 {len(paths)}개 (클래스당 5개 이상 필요)")
        for p in paths:
            rec = load_record(p)
            rec["label"] = labels[d.name]
            rec["class"] = d.name
            rec["added_in"] = "v2" if p in extra else "v1"
            records.append(rec)

            n_raw, _, _ = windows_for_record(
                rec, dict(resample=False, norm=False, img=False))
            n_rs, _, _ = windows_for_record(
                rec, dict(resample=True, norm=False, img=False))
            used = rec["n_used"]
            rows.append({
                "class": d.name,
                "video": rec["name"],
                "added_in": rec["added_in"],
                "fps": round(rec["fps"], 2),
                "used_sec": round(used / rec["fps"], 1),
                "detected_ratio": round(len(rec["frames"]) / max(used, 1), 3),
                "has_img_coords": rec["img"] is not None,
                "windows_raw": len(n_raw),
                "windows_resampled": len(n_rs),
            })

    out_name = "records_v2.pkl" if v2 else "records.pkl"
    with open(OUTPUT_DIR / out_name, "wb") as f:
        pickle.dump(records, f)
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / ("dataset_summary_v2.csv" if v2 else "dataset_summary.csv"),
              index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print("\n클래스별 합계")
    print(df.groupby("class")[["windows_raw", "windows_resampled"]].agg(["count", "sum"]))
    print(f"\n저장: {OUTPUT_DIR / out_name}")
    print(f"라벨: {labels}")

    low = df[df["detected_ratio"] < 0.7]
    if len(low):
        print("\n[확인 필요] 검출률 70% 미만 영상 (다른 영상으로 교체 고려):")
        print(low[["class", "video", "detected_ratio"]].to_string(index=False))


if __name__ == "__main__":
    main()
