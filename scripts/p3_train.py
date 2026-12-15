# scripts/p3_train.py
# 실험 실행 + 최종 모델 학습
#
#   python scripts/p3_train.py --exp E0          # 실험 하나
#   python scripts/p3_train.py --exp all         # E0~E7 전부 (결과 표 생성)
#   python scripts/p3_train.py --exp all --seeds 3   # 시드 3개로 반복 (차이가 우연인지 확인)
#   python scripts/p3_train.py --final E0 E6     # 전체 학습 영상으로 최종 모델 저장
#
# 평가 원칙
#   - 항상 '영상 단위'로 나눔 (같은 영상의 윈도우가 학습/검증에 섞이지 않음)
#   - 에폭 수는 고정, 검증 성능으로 에폭을 고르지 않음 (검증 점수 부풀림 방지)
#   - 테스트 영상(직접 촬영)은 여기서 절대 쓰지 않음 → p4에서만 사용

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, SEQ_LENGTH, mirror_windows, view_angle,  # noqa: E402
                    windows_for_record)

DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
VAL_RATIO = 0.2
N_SINGLE_SPLITS = 5     # E0: 무작위 영상 분할을 몇 번 바꿔 보는지

# ------------------------------------------------------------
# 실험 정의: 각 실험은 직전 실험에서 '한 가지'만 바꿈
# desc의 진단은 가설입니다. 실제 결과를 보고 보고서에 맞게 고쳐 쓰세요.
# ------------------------------------------------------------
BASE = dict(eval="single", resample=False, norm=False, std=False,
            img=False, model="mlp", mirror=False, angles=False, data="v1")
EXPERIMENTS = {
    "E0": dict(BASE, change="베이스라인 (제공 MLP, 원본 world 좌표, 무작위 영상 분할)"),
    "E1": dict(BASE, eval="lovo",
               change="평가: 단일 분할 → 영상 단위 교차검증(leave-one-video-out)"),
    "E2": dict(BASE, eval="lovo", resample=True,
               change="전처리: 30fps 리샘플링 + 짧은 검출 실패 구간 보간"),
    "E3": dict(BASE, eval="lovo", resample=True, norm=True, std=True,
               change="전처리: 방향(yaw)·몸통 길이 정규화 + 특징 표준화"),
    "E4": dict(BASE, eval="lovo", resample=True, norm=True, std=True, img=True,
               change="입력: 이미지 좌표의 골반·발목 높이 추가 (점프 정보)"),
    "E5": dict(BASE, eval="lovo", resample=True, norm=True, std=True, img=True,
               model="cnn", change="모델: MLP → 시간축 1D-CNN"),
    "E6": dict(BASE, eval="lovo", resample=True, norm=True, std=True, img=True,
               model="cnn", mirror=True, change="학습: 좌우 반전 증강"),
    "E7": dict(BASE, eval="lovo", resample=True, norm=True, std=True,
               model="mlp_drop",
               change="모델: E3 기준 MLP에 Dropout(0.5) 추가 (과적합 완화)"),
    "E8": dict(BASE, eval="lovo", resample=True, std=True, angles=True,
               change="입력: E3 기준, 좌표 99개 → 관절 각도·수직 높이 17개 (촬영 방향에 덜 민감)"),
    "E9": dict(BASE, eval="lovo", resample=True, norm=True, std=True, data="v2",
               change="데이터: E3 기준, 정면(20° 미만) 스쿼트 영상 추가 (데이터셋 v2)"),
}


# ------------------------------------------------------------
# 모델
# ------------------------------------------------------------
class ActionMLP(nn.Module):
    """제공된 베이스라인 MLP (구조 그대로, 입력 크기만 인자로)."""

    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class DropoutMLP(nn.Module):
    """베이스라인 MLP와 같은 층 구성 + 은닉층마다 Dropout (과적합 완화용)."""

    def __init__(self, input_size=30 * 99, num_classes=3, dropout=0.5):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class TemporalCNN(nn.Module):
    """
    시간축 1D 합성곱. 동작이 윈도우 앞/뒤 어디에 있어도 같은 필터가 반응하고,
    마지막에 시간 평균을 내므로 위치에 덜 민감함. 파라미터도 MLP보다 적음.
    입력 (B, T, F) → (B, F, T)
    """

    def __init__(self, in_features, num_classes=3, hidden=64, dropout=0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(in_features, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.network(x.transpose(1, 2))


def build_model(cfg, n_features, num_classes):
    if cfg["model"] == "mlp":
        return ActionMLP(input_size=SEQ_LENGTH * n_features, num_classes=num_classes)
    if cfg["model"] == "mlp_drop":
        return DropoutMLP(input_size=SEQ_LENGTH * n_features, num_classes=num_classes)
    if cfg["model"] == "cnn":
        return TemporalCNN(n_features, num_classes=num_classes)
    raise ValueError(cfg["model"])


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------
# 데이터
# ------------------------------------------------------------
def load_records(version="v1"):
    name = "records.pkl" if version == "v1" else f"records_{version}.pkl"
    with open(DATA_DIR / name, "rb") as f:
        records = pickle.load(f)
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    return records, labels


def stack(records, idx, cfg, train):
    Xs, ys = [], []
    n_img = 0
    for i in idx:
        X, _, n_img = windows_for_record(records[i], cfg)
        if len(X) == 0:
            continue
        Xs.append(X)
        ys.append(np.full(len(X), records[i]["label"], dtype=np.int64))
        if train and cfg["mirror"]:
            Xs.append(mirror_windows(X, n_img))
            ys.append(np.full(len(X), records[i]["label"], dtype=np.int64))
    if not Xs:
        return None, None
    return np.concatenate(Xs), np.concatenate(ys)


def single_splits(records, n_splits, seed=42):
    """원래 p2와 같은 방식: 클래스마다 영상을 섞어 20%를 검증으로."""
    splits = []
    for k in range(n_splits):
        rng = np.random.default_rng(seed + k)
        train, val = [], []
        for c in sorted({r["label"] for r in records}):
            idx = [i for i, r in enumerate(records) if r["label"] == c]
            idx = sorted(idx, key=lambda i: records[i]["name"])
            rng.shuffle(idx)
            n_val = min(max(1, round(len(idx) * VAL_RATIO)), len(idx) - 1)
            val += idx[:n_val]
            train += idx[n_val:]
        splits.append((train, val))
    return splits


def lovo_splits(records):
    """
    fold k: 클래스마다 k번째 영상 하나씩을 검증으로.
    fold 수 = 가장 많은 클래스의 영상 수. 영상이 적은 클래스는 앞 영상부터 다시 돌아가며
    검증에 쓰이므로(k % n), 모든 영상이 최소 한 번은 검증됨. (클래스당 5개씩이면 기존과 동일)
    """
    by_class = {}
    for i, r in enumerate(records):
        by_class.setdefault(r["label"], []).append(i)
    for c in by_class:
        by_class[c].sort(key=lambda i: records[i]["name"])
    n_folds = max(len(v) for v in by_class.values())
    splits = []
    for k in range(n_folds):
        val = [v[k % len(v)] for v in by_class.values()]
        train = [i for i in range(len(records)) if i not in val]
        splits.append((train, val))
    return splits


# ------------------------------------------------------------
# 학습
# ------------------------------------------------------------
def train_model(cfg, X_tr, y_tr, num_classes, seed, X_val=None, y_val=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = np.zeros(X_tr.shape[2], dtype=np.float32)
    std = np.ones(X_tr.shape[2], dtype=np.float32)
    if cfg["std"]:
        mean = X_tr.reshape(-1, X_tr.shape[2]).mean(0)
        std = X_tr.reshape(-1, X_tr.shape[2]).std(0) + 1e-6

    def prep(X):
        return torch.tensor((X - mean) / std, dtype=torch.float32)

    loader = DataLoader(TensorDataset(prep(X_tr), torch.tensor(y_tr)),
                        batch_size=BATCH_SIZE, shuffle=True)
    model = build_model(cfg, X_tr.shape[2], num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    crit = nn.CrossEntropyLoss()

    history = []
    for epoch in range(EPOCHS):
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            logits = model(X)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            tot += len(y)
        row = {"epoch": epoch + 1, "train_loss": loss_sum / tot, "train_acc": correct / tot}
        if X_val is not None:
            p = predict_proba(model, X_val, mean, std)
            row["val_acc"] = float((p.argmax(1) == y_val).mean())
            row["val_loss"] = float(-np.log(p[np.arange(len(y_val)), y_val] + 1e-9).mean())
        history.append(row)
    return model, mean, std, history


@torch.no_grad()
def predict_proba(model, X, mean, std):
    device = next(model.parameters()).device
    model.eval()
    out = []
    Xn = torch.tensor((X - mean) / std, dtype=torch.float32)
    for i in range(0, len(Xn), 256):
        out.append(torch.softmax(model(Xn[i:i + 256].to(device)), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model_num_classes(model)))


def model_num_classes(model):
    return list(model.parameters())[-1].shape[0]


# ------------------------------------------------------------
# 실험
# ------------------------------------------------------------
def run_experiment(name, records, labels, n_seeds=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    cfg = EXPERIMENTS[name]
    class_names = sorted(labels, key=labels.get)
    C = len(class_names)
    splits = single_splits(records, N_SINGLE_SPLITS) if cfg["eval"] == "single" \
        else lovo_splits(records)

    print(f"\n===== {name}: {cfg['change']} =====")
    fold_rows, histories, y_true_all, y_pred_all = [], [], [], []
    wrong_rows, video_rows = [], []
    n_params, n_feat = None, None
    runs = [(s, k, tr, va) for s in range(n_seeds) for k, (tr, va) in enumerate(splits)]
    for s, k, tr, va in runs:
        X_tr, y_tr = stack(records, tr, cfg, train=True)
        X_va, y_va = stack(records, va, cfg, train=False)
        if X_va is None:
            print(f"  fold {k}: 검증 윈도우 없음, 건너뜀")
            continue
        # seed 0은 이전 실행(시드 1개)과 같은 초기값
        model, mean, std, hist = train_model(cfg, X_tr, y_tr, C, seed=k + 100 * s,
                                             X_val=X_va, y_val=y_va)
        n_params, n_feat = count_params(model), X_tr.shape[2]
        histories.append(pd.DataFrame(hist))

        # 영상별 결과 (어떤 영상이 틀리는지 → 실패 분석용)
        for i in va:
            Xv, span, _ = windows_for_record(records[i], cfg)
            if len(Xv) == 0:
                continue
            p = predict_proba(model, Xv, mean, std)
            pred = p.argmax(1)
            y = records[i]["label"]
            video_rows.append({"seed": s, "video": records[i]["name"],
                               "class": class_names[y], "n_windows": len(pred),
                               "correct": int((pred == y).sum())})
            y_true_all += [y] * len(pred)
            y_pred_all += list(pred)
            for (t0, t1), pr, pp in zip(span, pred, p):
                if pr != y:
                    wrong_rows.append({
                        "seed": s, "fold": k, "video": records[i]["name"],
                        "true": class_names[y], "pred": class_names[pr],
                        "conf": round(float(pp[pr]), 3),
                        "start_sec": round(t0, 2), "end_sec": round(t1, 2),
                    })
        acc = hist[-1]["val_acc"]
        fold_rows.append({"seed": s, "fold": k, "train_acc": hist[-1]["train_acc"],
                          "val_acc": acc,
                          "val_videos": ", ".join(records[i]["name"] for i in va)})
        print(f"  seed {s} fold {k}: train {hist[-1]['train_acc']:.3f} | val {acc:.3f} "
              f"| 검증 영상 {len(va)}개, 윈도우 {len(y_va)}개")

    folds = pd.DataFrame(fold_rows)
    per_fold = folds.groupby("fold")["val_acc"].mean()      # 시드 평균한 fold별 정확도
    per_seed = folds.groupby("seed")["val_acc"].mean()      # 시드별 전체 평균
    y_true_all, y_pred_all = np.array(y_true_all), np.array(y_pred_all)
    cm = confusion_matrix(y_true_all, y_pred_all, labels=range(C))
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    off = cm.copy().astype(float)
    np.fill_diagonal(off, -1)
    a, b = np.unravel_index(off.argmax(), off.shape)

    summary = {
        "exp": name,
        "change": cfg["change"],
        "data": cfg.get("data", "v1"),
        "n_videos": len(records),
        "eval": "무작위 분할 x%d" % len(splits) if cfg["eval"] == "single"
                else "LOVO %d-fold" % len(splits),
        "model": cfg["model"],
        "n_features": n_feat,
        "input_shape": f"(B, {SEQ_LENGTH}, {n_feat})",
        "n_params": n_params,
        "train_acc": round(folds["train_acc"].mean(), 3),
        "n_seeds": n_seeds,
        "val_acc_mean": round(folds["val_acc"].mean(), 3),
        "val_acc_std": round(per_fold.std(ddof=0), 3),       # fold(영상) 간 차이
        "seed_std": round(per_seed.std(ddof=0), 3),          # 초기값(시드)만 바꿨을 때 차이
        "val_acc_min": round(per_fold.min(), 3),
        "val_acc_max": round(per_fold.max(), 3),
        "pooled_val_acc": round(float((y_true_all == y_pred_all).mean()), 3),
        **{f"recall_{c}": round(float(r), 3) for c, r in zip(class_names, recall)},
        "most_confused": f"{class_names[a]}→{class_names[b]} ({int(cm[a, b])})"
                         if cm[a, b] > 0 else "없음",
    }

    out = RESULT_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "folds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(wrong_rows).to_csv(out / "wrong_windows.csv", index=False,
                                    encoding="utf-8-sig")
    # 영상별 정확도 + 촬영 방향 (어떤 각도의 영상에서 틀리는지)
    pv = pd.DataFrame(video_rows).groupby(["video", "class"], as_index=False)[
        ["n_windows", "correct"]].sum()
    pv["acc"] = (pv["correct"] / pv["n_windows"]).round(3)
    views = {r["name"]: float(np.median(view_angle(r["world"]))) for r in records}
    pv["view_deg"] = pv["video"].map(views).round(1)
    pv.sort_values(["class", "view_deg"]).to_csv(out / "per_video.csv", index=False,
                                                 encoding="utf-8-sig")
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
    plt.title(f"{name} validation confusion matrix (all folds"
              + (f" x {n_seeds} seeds)" if n_seeds > 1 else ")"))
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=200)
    plt.close()

    h = pd.concat(histories).groupby("epoch").mean()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h.index, h["train_loss"], label="train")
    ax[0].plot(h.index, h["val_loss"], label="val")
    ax[0].set_title("loss (mean over folds)")
    ax[1].plot(h.index, h["train_acc"], label="train")
    ax[1].plot(h.index, h["val_acc"], label="val")
    ax[1].set_title("accuracy (mean over folds)")
    for x in ax:
        x.set_xlabel("epoch")
        x.legend()
        x.grid(alpha=0.3)
    plt.suptitle(name)
    plt.tight_layout()
    plt.savefig(out / "learning_curve.png", dpi=200)
    plt.close()

    print(f"  → val {summary['val_acc_mean']:.3f} ± {summary['val_acc_std']:.3f} "
          f"(min {summary['val_acc_min']:.3f}, max {summary['val_acc_max']:.3f}, "
          f"시드 간 ±{summary['seed_std']:.3f}) "
          f"| train {summary['train_acc']:.3f} | 가장 헷갈림: {summary['most_confused']}")
    return summary


def update_table(summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = RESULT_DIR / "experiments.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    new = pd.DataFrame(summaries)
    if len(old):
        old = old[~old["exp"].isin(new["exp"])]
    table = pd.concat([old, new]).sort_values("exp")
    table.to_csv(path, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(1.3 * len(table) + 2, 4))
    ax.bar(table["exp"], table["val_acc_mean"], yerr=table["val_acc_std"],
           capsize=4, color="steelblue", label="val (mean ± std)")
    ax.plot(table["exp"], table["train_acc"], "o--", color="gray", label="train")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy")
    ax.set_title("Experiments")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "experiments.png", dpi=200)
    plt.close()
    print(f"\n결과 표: {path}")
    cols = ["exp", "change", "n_seeds", "train_acc", "val_acc_mean", "val_acc_std",
            "seed_std", "most_confused"]
    print(table[[c for c in cols if c in table.columns]].to_string(index=False))


def train_final(name, records, labels):
    cfg = EXPERIMENTS[name]
    X, y = stack(records, range(len(records)), cfg, train=True)
    model, mean, std, hist = train_model(cfg, X, y, len(labels), seed=0)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"{name}.pth"
    torch.save({
        "state_dict": model.state_dict(),
        "cfg": cfg,
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "labels": labels,
        "n_features": X.shape[2],
    }, path)
    print(f"최종 모델 저장: {path} | 학습 윈도우 {len(y)}개 | "
          f"train acc {hist[-1]['train_acc']:.3f} | 파라미터 {count_params(model):,}")


def eval_on_extra(name):
    """
    v1으로 학습한 최종 모델(예: E3)이 v2에서 새로 추가된 영상(한 번도 본 적 없음)을
    얼마나 맞히는지 평가. 같은 영상의 E9 교차검증 정확도와 나란히 저장.
    → 테스트 영상을 쓰지 않고도 '데이터 추가의 효과'를 보여 주는 근거.
    """
    ckpt = torch.load(MODEL_DIR / f"{name}.pth", map_location="cpu", weights_only=False)
    labels = ckpt["labels"]
    class_names = sorted(labels, key=labels.get)
    model = build_model(ckpt["cfg"], ckpt["n_features"], len(labels))
    model.load_state_dict(ckpt["state_dict"])
    mean = np.array(ckpt["mean"], dtype=np.float32)
    std = np.array(ckpt["std"], dtype=np.float32)

    records, _ = load_records("v2")
    rows = []
    for r in records:
        if r.get("added_in") != "v2":
            continue
        X, _, _ = windows_for_record(r, ckpt["cfg"])
        if len(X) == 0:
            continue
        pred = predict_proba(model, X, mean, std).argmax(1)
        counts = {c: int((pred == i).sum()) for i, c in enumerate(class_names)}
        rows.append({"video": r["name"], "class": r["class"],
                     "view_deg": round(float(np.median(view_angle(r["world"]))), 1),
                     "n_windows": len(pred),
                     f"acc_{name}_trained_v1": round(float((pred == r["label"]).mean()), 3),
                     **{f"pred_{c}": n for c, n in counts.items()}})
    df = pd.DataFrame(rows)
    pv = RESULT_DIR / "E9" / "per_video.csv"
    if pv.exists() and len(df):
        e9 = pd.read_csv(pv)[["video", "acc"]].rename(columns={"acc": "acc_E9_lovo"})
        df = df.merge(e9, on="video", how="left")
    df.to_csv(RESULT_DIR / f"extra_eval_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n===== v2 추가 영상 평가: {name}(v1 학습) vs E9(교차검증) =====")
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*", default=[], help="E0 E1 ... 또는 all")
    ap.add_argument("--final", nargs="*", default=[], help="최종 학습할 실험 이름")
    ap.add_argument("--eval-extra", nargs="*", default=[],
                    help="v1 최종 모델로 v2 추가 영상 평가 (예: E3)")
    ap.add_argument("--seeds", type=int, default=1,
                    help="실험마다 초기값(시드)을 몇 번 바꿔 반복할지 (차이가 우연인지 확인용)")
    args = ap.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    cache = {}

    def data_for(exp):
        v = EXPERIMENTS[exp].get("data", "v1")
        if v not in cache:
            cache[v] = load_records(v)
            print(f"데이터셋 {v}: 영상 {len(cache[v][0])}개, 클래스 {cache[v][1]}")
        return cache[v]

    exps = list(EXPERIMENTS) if args.exp == ["all"] else args.exp
    if exps:
        update_table([run_experiment(e, *data_for(e), args.seeds) for e in exps])
    for e in args.final:
        train_final(e, *data_for(e))
    for e in args.eval_extra:
        eval_on_extra(e)
    if not exps and not args.final and not args.eval_extra:
        ap.print_help()


if __name__ == "__main__":
    main()
