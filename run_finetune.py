"""2단계: 수업 코드(KOELECTRA-Finetune.py)를 수정 없이 실행하고, 결과로 그래프·평가표를 만드는 파일

- 수업 코드는 한 글자도 고치지 않고 runpy로 그대로 실행한다.
- 단, 최신 transformers에서는 수업 코드의 저장 부분(`if not param.is_contiguous:` → 괄호가 빠져 동작하지 않음) 때문에
  저장할 때 에러가 나므로, '저장 직전에 텐서를 정리(contiguous)'하는 동작만 덧붙인다.
- 실행이 끝나면 수업 코드가 만든 변수(epoch_results, valid_preds 등)를 받아서
  ① epoch별 loss·정확도 그래프 ② 검증 데이터 평가(혼동행렬, 서비스별·속성별 정확도)를 저장한다.
"""
import json
import os
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import transformers
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
STONE = Path.home() / "PycharmProjects" / "stone"
OUT = STONE / "model_results" if STONE.exists() else HERE / "model_results"
FIG = STONE / "figures" if STONE.exists() else OUT
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

if not (HERE / "ratings_train2.txt").exists():
    raise SystemExit("ratings_train2.txt가 없습니다. 먼저 make_input.py를 실행하세요.")

# ---- 저장 에러 방지 (수업 코드는 그대로) ----
_original_save = transformers.PreTrainedModel.save_pretrained
def _save_contiguous(self, *args, **kwargs):
    for p in self.parameters():
        p.data = p.data.contiguous()
    return _original_save(self, *args, **kwargs)
transformers.PreTrainedModel.save_pretrained = _save_contiguous

# ---- 수업 코드 실행 ----
os.chdir(HERE)
g = runpy.run_path(str(HERE / "KOELECTRA-Finetune.py"), run_name="__main__")

# ---- ① epoch별 결과 저장 + 그래프 ----
res = pd.DataFrame(g["epoch_results"], columns=["train_loss", "train_acc", "valid_acc"])
res.index = res.index + 1; res.index.name = "epoch"
res.round(4).to_csv(OUT / "epoch_results.csv", encoding="utf-8-sig")
print("\n저장:", OUT / "epoch_results.csv")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"     # 윈도우 한글 글꼴
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(res.index, res["train_loss"], marker="o", color="#C44E52")
    ax[0].set_title("Epoch별 학습 손실(Train Loss)"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss")
    ax[0].set_xticks(res.index)
    ax[1].plot(res.index, res["train_acc"], marker="o", label="Train 정확도")
    ax[1].plot(res.index, res["valid_acc"], marker="s", label="Valid 정확도")
    ax[1].set_title("Epoch별 정확도(Accuracy)"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy")
    ax[1].set_xticks(res.index); ax[1].set_ylim(0.5, 1.0); ax[1].legend()
    for x, y in zip(res.index, res["valid_acc"]):
        ax[1].annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / "model_epoch_curve.png", dpi=150); plt.close()
    print("저장:", FIG / "model_epoch_curve.png")
except ImportError:
    print("matplotlib이 없어 그래프는 건너뜀 (pip install matplotlib 후 다시 실행)")

# ---- ② 검증 데이터(600건) 평가 ----
# 수업 코드와 똑같이 random_state=2026, test_size=0.2로 나누면 같은 검증 데이터 위치가 나온다.
data = g["dataset"].reset_index(drop=True)
_, valid_idx = train_test_split(np.arange(len(data)), test_size=0.2, random_state=2026)
valid = data.iloc[valid_idx].copy()
valid["pred"] = np.array(g["valid_preds"])          # 수업 코드의 마지막 epoch 예측값
assert (valid["label"].values == np.array(g["valid_true"])).all(), "검증 데이터 순서가 맞지 않습니다"

# 서비스·속성 정보 붙이기
src = STONE / "dataset" / "labeled_dataset.csv"
if not src.exists(): src = HERE / "labeled_dataset.csv"
if src.exists():
    meta = pd.read_csv(src, encoding="utf-8-sig")[["reviewId", "service", "score", "at", "aspects"]]
    valid = valid.merge(meta, left_on="id", right_on="reviewId", how="left").drop(columns="reviewId")

y, p = valid["label"].values, valid["pred"].values
metrics = {
    "n_valid": int(len(valid)),
    "accuracy": round(float(accuracy_score(y, p)), 4),
    "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
    "confusion_matrix(행=정답 부정/긍정, 열=예측)": confusion_matrix(y, p, labels=[0, 1]).tolist(),
    "report": classification_report(y, p, labels=[0, 1], target_names=["부정", "긍정"], output_dict=True),
}
if "service" in valid:
    metrics["service_acc"] = valid.assign(ok=valid["label"] == valid["pred"]).groupby("service")["ok"].mean().round(4).to_dict()
    asp = valid.assign(ok=valid["label"] == valid["pred"]).assign(aspects=valid["aspects"].str.split("|")).explode("aspects")
    metrics["aspect_acc"] = asp.groupby("aspects")["ok"].agg(["mean", "count"]).round(4).to_dict(orient="index")
(OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
valid.to_csv(OUT / "valid_predictions.csv", index=False, encoding="utf-8-sig")

print("\n==== 검증 데이터 평가 ====")
print(classification_report(y, p, labels=[0, 1], target_names=["부정", "긍정"]))
print("혼동행렬 (행=정답, 열=예측, 순서: 부정 긍정)\n", confusion_matrix(y, p, labels=[0, 1]))
print("\n저장:", OUT / "metrics.json")
print("저장:", OUT / "valid_predictions.csv  (틀린 예측은 label과 pred가 다른 행)")
print("\n완료! model_results 폴더를 확인하세요.")
