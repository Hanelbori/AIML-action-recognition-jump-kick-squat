# scripts/p4_predict.py
# 직접 촬영한 테스트 영상으로 예측 + 데모 영상/타임라인/혼동 행렬 생성
#
#   python scripts/p4_predict.py --name test1 --models E0 E6
#
# 필요한 파일
#   data/test_keypoints/test1.npz      (p1이 data/test_videos/test1.mp4에서 추출)
#   data/test_videos/test1.mp4         (데모 영상에 원본 화면을 쓰기 위해)
#   data/test_videos/test1_labels.csv  (선택) 정답 구간: start,end,label  (초 단위)
#
# --models의 마지막 모델이 데모 영상에 표시되고, 나머지는 비교용(베이스라인 등)

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_record, windows_for_record  # noqa: E402

CKPT_DIR = ROOT / "checkpoints"
VIDEO_DIR = ROOT / "data" / "test_videos"
KP_DIR = ROOT / "data" / "test_keypoints"
OUT_DIR = ROOT / "data" / "output"
RESULT_DIR = ROOT / "results"

# 클래스 색 (BGR) — 클래스 이름 순서대로
PALETTE = [(230, 130, 40), (80, 175, 60), (0, 140, 255), (180, 80, 170), (60, 60, 220)]

POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
              (23, 24), (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26),
              (26, 28), (28, 30), (30, 32), (28, 32), (0, 11), (0, 12)]


# ------------------------------------------------------------
# 모델
# ------------------------------------------------------------
def load_model(name):
    import torch
    from p3_train import build_model, predict_proba

    ckpt = torch.load(CKPT_DIR / f"{name}.pth", map_location="cpu", weights_only=False)
    labels = ckpt["labels"]
    model = build_model(ckpt["cfg"], ckpt["n_features"], len(labels))
    model.load_state_dict(ckpt["state_dict"])
    mean = np.array(ckpt["mean"], dtype=np.float32)
    std = np.array(ckpt["std"], dtype=np.float32)

    def predict(X):
        return predict_proba(model, X, mean, std)

    return ckpt["cfg"], labels, predict


# ------------------------------------------------------------
# 정답 / 예측 정리
# ------------------------------------------------------------
def load_gt(name):
    path = VIDEO_DIR / f"{name}_labels.csv"
    if not path.exists():
        print(f"[알림] 정답 파일 없음 ({path.name}) → 정확도 없이 예측만 표시")
        return None
    gt = pd.read_csv(path)
    gt["label"] = gt["label"].str.strip().str.lower()
    return gt


def gt_at(gt, t):
    if gt is None:
        return None
    hit = gt[(gt["start"] <= t) & (t < gt["end"])]
    return hit["label"].iloc[0] if len(hit) else None


def window_predictions(rec, cfg, predict, class_names, gt):
    X, span, _ = windows_for_record(rec, cfg)
    if len(X) == 0:
        raise ValueError("유효한 30프레임 윈도우가 없습니다.")
    P = predict(X)
    df = pd.DataFrame({
        "start_sec": span[:, 0],
        "end_sec": span[:, 1],
        "pred": [class_names[i] for i in P.argmax(1)],
        "conf": P.max(1),
    })
    for j, c in enumerate(class_names):
        df[f"p_{c}"] = P[:, j]
    df["true"] = [gt_at(gt, (a + b) / 2) for a, b in span]
    return df, P


def per_frame_probs(times, df, P):
    """영상 각 시각에 대해, 그 시각을 덮는 윈도우들의 확률 평균 (없으면 NaN)."""
    out = np.full((len(times), P.shape[1]), np.nan)
    s, e = df["start_sec"].values, df["end_sec"].values
    for i, t in enumerate(times):
        m = (s <= t) & (t <= e)
        if m.any():
            out[i] = P[m].mean(0)
    return out


# ------------------------------------------------------------
# 그림
# ------------------------------------------------------------
def save_timeline(name, results, class_names, gt, duration, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = [tuple(c / 255 for c in PALETTE[i % len(PALETTE)][::-1])
              for i in range(len(class_names))]
    rows = ["ground truth"] + list(results)
    fig, ax = plt.subplots(figsize=(12, 1.0 + 0.6 * len(rows)))

    if gt is not None:
        for _, r in gt.iterrows():
            if r["label"] in class_names:
                ax.barh(0, r["end"] - r["start"], left=r["start"], height=0.6,
                        color=colors[class_names.index(r["label"])])
    for k, (m, (df, _)) in enumerate(results.items(), start=1):
        for _, r in df.iterrows():
            ax.barh(k, r["end_sec"] - r["start_sec"], left=r["start_sec"], height=0.6,
                    color=colors[class_names.index(r["pred"])],
                    alpha=0.35 + 0.65 * r["conf"])
            if isinstance(r["true"], str) and r["true"] != r["pred"]:
                ax.plot((r["start_sec"] + r["end_sec"]) / 2, k + 0.42, "v",
                        color="red", ms=5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.invert_yaxis()
    ax.set_xlim(0, duration)
    ax.set_xlabel("time (s)   |   darker = higher confidence,  red marker = wrong window")
    ax.legend(handles=[Patch(color=colors[i], label=c) for i, c in enumerate(class_names)],
              loc="upper right", bbox_to_anchor=(1.0, 1.35), ncol=len(class_names))
    ax.set_title(f"Test video: {name}", loc="left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_confusion(df, class_names, title, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    d = df[df["true"].isin(class_names)]
    cm = confusion_matrix(d["true"], d["pred"], labels=class_names)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def draw_frame(frame, pts, probs, class_names, truth, model_name):
    H, W = frame.shape[:2]
    s = min(H, W) / 720

    if pts is not None:
        xy = np.stack([pts[:, 0] * W, (1 - pts[:, 1]) * H], 1).astype(int)
        for a, b in POSE_EDGES:
            cv2.line(frame, tuple(xy[a]), tuple(xy[b]), (255, 255, 255), max(1, int(3 * s)),
                     cv2.LINE_AA)
        for p in xy[11:]:
            cv2.circle(frame, tuple(p), max(2, int(4 * s)), (0, 200, 255), -1, cv2.LINE_AA)

    pw, ph = int(380 * s), int((95 + 34 * len(class_names)) * s)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (pw, ph), (20, 20, 20), -1)
    frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    if np.isnan(probs).any():
        pred, conf, border = None, 0.0, (128, 128, 128)
        cv2.putText(frame, "PRED: (no window)", (int(12 * s), int(38 * s)), font,
                    0.9 * s, (200, 200, 200), max(1, int(2 * s)), cv2.LINE_AA)
    else:
        k = int(np.argmax(probs))
        pred, conf = class_names[k], float(probs[k])
        cv2.putText(frame, f"PRED: {pred.upper()} {conf * 100:.0f}%",
                    (int(12 * s), int(38 * s)), font, 0.9 * s,
                    PALETTE[k % len(PALETTE)], max(1, int(2 * s)), cv2.LINE_AA)
        if truth is None:
            border = (128, 128, 128)
        else:
            border = (60, 200, 60) if truth == pred else (40, 40, 230)

    t_txt = f"TRUE: {truth.upper()}" if truth else "TRUE: -"
    if truth and pred and truth != pred:
        t_txt += "   WRONG"
    cv2.putText(frame, t_txt, (int(12 * s), int(72 * s)), font, 0.7 * s, border,
                max(1, int(2 * s)), cv2.LINE_AA)

    for j, c in enumerate(class_names):
        y = int((95 + 34 * j) * s)
        p = 0.0 if np.isnan(probs[j]) else float(probs[j])
        cv2.putText(frame, c, (int(12 * s), y + int(20 * s)), font, 0.6 * s,
                    (230, 230, 230), max(1, int(1.5 * s)), cv2.LINE_AA)
        x0, x1 = int(110 * s), int(360 * s)
        cv2.rectangle(frame, (x0, y + int(6 * s)), (x1, y + int(24 * s)), (70, 70, 70), -1)
        cv2.rectangle(frame, (x0, y + int(6 * s)), (x0 + int((x1 - x0) * p), y + int(24 * s)),
                      PALETTE[j % len(PALETTE)], -1)

    cv2.putText(frame, f"model {model_name}", (int(12 * s), H - int(14 * s)), font,
                0.5 * s, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (W - 1, H - 1), border, max(4, int(8 * s)))
    return frame


def render_demo(video_path, rec, df, P, class_names, gt, model_name, out_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or rec["fps"]
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    probs = per_frame_probs(np.arange(n) / fps, df, P)

    pts_by_frame = {}
    if rec["img"] is not None:
        pts_by_frame = {int(f): rec["img"][i] for i, f in enumerate(rec["frames"])}

    tmp = out_path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pr = probs[i] if i < len(probs) else np.full(len(class_names), np.nan)
        frame = draw_frame(frame, pts_by_frame.get(i), pr, class_names,
                           gt_at(gt, i / fps), model_name)
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()

    # 가능하면 H.264로 변환 (브라우저·E-class 재생 호환성)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp),
                        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        str(out_path)], check=False)
    if out_path.exists():
        tmp.unlink()
    else:
        tmp.rename(out_path)
    print(f"데모 영상: {out_path}")


# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="테스트 영상 이름 (확장자 제외)")
    ap.add_argument("--models", nargs="+", default=["E0", "E6"],
                    help="비교할 모델들, 마지막 것이 데모에 표시됨")
    ap.add_argument("--no-video", action="store_true", help="데모 영상 생성 생략")
    args = ap.parse_args()

    rec = load_record(KP_DIR / f"{args.name}.npz")
    gt = load_gt(args.name)
    out_dir = RESULT_DIR / f"test_{args.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results, rows, class_names = {}, [], None
    for m in args.models:
        cfg, labels, predict = load_model(m)
        names = sorted(labels, key=labels.get)
        if class_names is not None and names != class_names:
            raise ValueError("모델들의 클래스가 다릅니다.")
        class_names = names
        df, P = window_predictions(rec, cfg, predict, class_names, gt)
        results[m] = (df, P)
        df.round(4).to_csv(out_dir / f"{m}_windows.csv", index=False, encoding="utf-8-sig")

        d = df[df["true"].isin(class_names)]
        row = {"model": m, "windows": len(df), "windows_with_gt": len(d)}
        if len(d):
            row["test_acc"] = round(float((d["true"] == d["pred"]).mean()), 3)
            for c in class_names:
                dc = d[d["true"] == c]
                row[f"recall_{c}"] = round(float((dc["pred"] == c).mean()), 3) if len(dc) else None
            save_confusion(df, class_names, f"{m} test confusion ({args.name})",
                           out_dir / f"{m}_confusion_matrix.png")
        rows.append(row)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    print("\n" + metrics.to_string(index=False))

    duration = rec["n_frames"] / rec["fps"]
    save_timeline(args.name, results, class_names, gt, duration, out_dir / "timeline.png")
    print(f"결과: {out_dir}")

    if not args.no_video:
        video = next((VIDEO_DIR / f"{args.name}{ext}" for ext in (".mp4", ".mov", ".MP4", ".MOV")
                      if (VIDEO_DIR / f"{args.name}{ext}").exists()), None)
        if video is None:
            print("[알림] 원본 영상이 없어 데모 영상은 건너뜀")
        else:
            m = args.models[-1]
            render_demo(video, rec, *results[m], class_names, gt, m,
                        OUT_DIR / f"{args.name}_demo_{m}.mp4")


if __name__ == "__main__":
    main()
