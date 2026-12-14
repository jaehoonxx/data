"""1단계: OTT 라벨링 데이터셋(labeled_dataset.csv)을 수업 코드 입력 형식(ratings_train2.txt)으로 바꾸는 파일

수업 코드는 같은 폴더의 ratings_train2.txt를 읽는다.
  형식: 탭(\t)으로 구분, 컬럼 = id, document, label (0=부정, 1=긍정)
수업 코드가 이 파일을 다시 8:2(학습 2,400 / 검증 600)로 나눠서 학습한다.
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
# OTT 프로젝트(stone) 위치. 다르면 아래 경로만 고치면 된다.
STONE = Path.home() / "PycharmProjects" / "stone"
SRC = STONE / "dataset" / "labeled_dataset.csv"

if not SRC.exists():
    SRC = HERE / "labeled_dataset.csv"          # 못 찾으면 이 폴더에 복사해 둔 파일을 쓴다
if not SRC.exists():
    raise SystemExit("labeled_dataset.csv를 찾지 못했습니다.\n"
                     "stone 프로젝트의 dataset/labeled_dataset.csv를 이 폴더(ott)에 복사한 뒤 다시 실행하세요.")

df = pd.read_csv(SRC, encoding="utf-8-sig")
out = pd.DataFrame({
    "id": df["reviewId"],
    # 탭·줄바꿈이 있으면 txt 형식이 깨지므로 공백으로 바꾼다
    "document": df["text"].astype(str).str.replace(r"[\t\r\n]+", " ", regex=True).str.strip(),
    "label": df["label"].astype(int),
})
out.to_csv(HERE / "ratings_train2.txt", sep="\t", index=False, encoding="utf-8")

print("읽은 파일:", SRC)
print(f"저장: {HERE / 'ratings_train2.txt'}  ({len(out):,}건)")
print("라벨 분포 (0=부정, 1=긍정):", out["label"].value_counts().sort_index().to_dict())
print("\n다음으로 run_finetune.py를 실행하세요.")
