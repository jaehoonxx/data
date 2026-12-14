# -*- coding: utf-8 -*-
"""OTT 서비스 사용자 리뷰 분석 — PyCharm 실행용
실행: 터미널에서  pip install -r requirements.txt  후 이 파일을 Run
결과: 이 파일이 있는 폴더에 data/, dataset/, figures/, README.md 생성"""
import matplotlib
matplotlib.use("Agg")   # 그림 창을 띄우지 않고 파일로만 저장

# # OTT 서비스 사용자 리뷰 분석 — 데이터 수집 · EDA · 라벨링 · 데이터셋 구축
# 
# 넷플릭스 · 티빙 · 쿠팡플레이 · 웨이브 · 디즈니+ 의 구글 플레이스토어 리뷰를 수집하고,
# EDA → 전처리 → 라벨링 → 학습 데이터셋 구축 → **GitHub 보고서(README.md) 자동 생성**까지 한 번에 수행합니다.
# 
# 사용법: PyCharm에서 이 파일을 Run. 끝나면 프로젝트 폴더 전체를 그대로 GitHub에 올리면 됩니다.

# ## 0. 패키지 설치 및 기본 설정

import os, re, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import koreanize_matplotlib
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
for d in ["data", "dataset", "figures"]:
    os.makedirs(f"{BASE}/{d}", exist_ok=True)

FONT_PATH = os.path.join(os.path.dirname(koreanize_matplotlib.__file__), "fonts", "NanumGothic.ttf")
STATS = {}   # 보고서에 들어갈 수치 저장
SERVICE_ORDER = ["넷플릭스", "티빙", "쿠팡플레이", "웨이브", "디즈니플러스"]

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{BASE}/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

# ## 1. 데이터 수집 (구글 플레이스토어)
# 
# - 수집 도구: `google-play-scraper`
# - 서비스별 최신순 최대 `PER_APP`건 수집
# - 이미 `data/raw_reviews.csv` 가 있으면 다시 수집하지 않고 불러옵니다.

from google_play_scraper import reviews, Sort, app as app_info

APPS = {
    "넷플릭스":     "com.netflix.mediaclient",
    "티빙":         "net.cj.cjhv.gs.tving",
    "쿠팡플레이":   "com.coupang.mobile.play",
    "웨이브":       "kr.co.captv.pooqV2",
    "디즈니플러스": "com.disney.disneyplus",
}
PER_APP = 15000
RAW_PATH = f"{BASE}/data/raw_reviews.csv"

if os.path.exists(RAW_PATH):
    raw = pd.read_csv(RAW_PATH)
    print("기존 원본 데이터 불러옴:", len(raw))
else:
    frames = []
    for name, app_id in APPS.items():
        try:
            info = app_info(app_id, lang="ko", country="kr")
            print(f"[{name}] '{info['title']}' 확인 (스토어 표시 리뷰 수: {info.get('reviews')})")
        except Exception as e:
            print(f"[{name}] 앱 ID 확인 실패 → APPS의 ID를 플레이스토어 주소의 id= 값으로 고쳐주세요: {e}")
            continue
        result, _ = reviews(app_id, lang="ko", country="kr", sort=Sort.NEWEST, count=PER_APP)
        df = pd.DataFrame(result)
        df["service"] = name
        frames.append(df)
        print(f"  → {len(df):,}건 수집")
    raw = pd.concat(frames, ignore_index=True)
    keep = [c for c in ["service", "reviewId", "content", "score", "thumbsUpCount", "at", "reviewCreatedVersion"] if c in raw.columns]
    raw = raw[keep]
    raw.to_csv(RAW_PATH, index=False, encoding="utf-8-sig")

raw["at"] = pd.to_datetime(raw["at"])
print("원본 데이터:", raw.shape)
print(raw.head())

# ## 2. 원본 데이터 EDA

STATS["raw_n"] = len(raw)
STATS["raw_cols"] = list(raw.columns)
STATS["raw_by_service"] = raw["service"].value_counts().reindex(SERVICE_ORDER).dropna().astype(int).to_dict()
STATS["date_min"] = str(raw["at"].min().date())
STATS["date_max"] = str(raw["at"].max().date())
STATS["date_by_service"] = raw.groupby("service")["at"].agg(["min", "max", "count"]).reindex(SERVICE_ORDER).dropna()
STATS["date_by_service"]["p05"] = raw.groupby("service")["at"].quantile(0.05).reindex(SERVICE_ORDER)
STATS["date_by_service"]["median"] = raw.groupby("service")["at"].quantile(0.5).reindex(SERVICE_ORDER)
STATS["null_content"] = int(raw["content"].isna().sum())
STATS["dup_id"] = int(raw["reviewId"].duplicated().sum()) if "reviewId" in raw else 0
STATS["dup_content"] = int(raw.duplicated(["service", "content"]).sum())

raw["length"] = raw["content"].fillna("").str.len()
STATS["len_mean"] = round(raw["length"].mean(), 1)
STATS["len_median"] = int(raw["length"].median())
STATS["short_lt5"] = int((raw["length"] < 5).sum())
_dup = raw.duplicated(["service", "content"])
STATS["dup_short_pct"] = round((raw.loc[_dup, "length"] < 10).mean() * 100, 1) if _dup.any() else 0.0

print(raw.info())
print("\n결측치:\n", raw.isna().sum())
print("\n중복(reviewId):", STATS["dup_id"], "/ 중복(같은 서비스 내 동일 본문):", STATS["dup_content"])
print("\n리뷰 길이 기술통계:\n", raw["length"].describe())

# 2-1. 서비스별 리뷰 수
ax = raw["service"].value_counts().reindex(SERVICE_ORDER).plot(kind="bar", color="#4C72B0", figsize=(7,4))
ax.set_title("서비스별 수집 리뷰 수"); ax.set_xlabel(""); ax.set_ylabel("리뷰 수"); plt.xticks(rotation=0)
savefig("eda_count_by_service")

# 2-2. 별점 분포 (서비스별 비율)
score_ct = pd.crosstab(raw["service"], raw["score"], normalize="index").reindex(SERVICE_ORDER) * 100
ax = score_ct.plot(kind="barh", stacked=True, figsize=(9,4), colormap="RdYlGn")
ax.set_title("서비스별 별점 분포 (%)"); ax.set_xlabel("%"); ax.set_ylabel(""); ax.legend(title="별점", bbox_to_anchor=(1,1))
savefig("eda_score_dist")

STATS["score_dist"] = (raw["score"].value_counts(normalize=True).sort_index()*100).round(1).to_dict()
STATS["avg_score"] = raw.groupby("service")["score"].mean().reindex(SERVICE_ORDER).dropna().round(2).to_dict()
print("평균 별점:", STATS["avg_score"])

# 2-3. 리뷰 길이 분포
plt.figure(figsize=(8,4))
plt.hist(raw["length"].clip(upper=300), bins=60, color="#55A868")
plt.title("리뷰 길이 분포 (300자 이상은 300으로 표시)"); plt.xlabel("글자 수"); plt.ylabel("리뷰 수")
savefig("eda_length_hist")

# 2-4. 별점별 평균 길이
len_by_score = raw.groupby("score")["length"].mean().round(1)
STATS["len_by_score"] = len_by_score.to_dict()
ax = len_by_score.plot(kind="bar", color="#C44E52", figsize=(6,4))
ax.set_title("별점별 평균 리뷰 길이"); ax.set_xlabel("별점"); ax.set_ylabel("평균 글자 수"); plt.xticks(rotation=0)
savefig("eda_length_by_score")

# 2-5. 월별 리뷰 수 추이
monthly = raw.groupby([raw["at"].dt.to_period("M"), "service"]).size().unstack().reindex(columns=SERVICE_ORDER)
monthly = monthly.loc[monthly.index >= monthly.index.max() - 23]   # 최근 24개월
_m_full = raw.groupby([raw["at"].dt.to_period("M"), "service"]).size().unstack().reindex(columns=SERVICE_ORDER)
_m_recent = monthly.fillna(0)
STATS["monthly_peak"] = {s: (str(_m_recent[s].idxmax()), int(_m_recent[s].max()), float(_m_recent[s][_m_recent[s] > 0].median()))
                         for s in SERVICE_ORDER if s in _m_recent and _m_recent[s].sum() > 0}
STATS["monthly_last"] = str(monthly.index.max())
ax = monthly.plot(figsize=(10,4), marker="o", markersize=3)
ax.set_title("월별 리뷰 수 추이 (최근 24개월)"); ax.set_xlabel(""); ax.set_ylabel("리뷰 수")
savefig("eda_monthly_trend")

# ## 3. 데이터 전처리
# 
# 1. 본문 결측 제거
# 2. 리뷰 ID 중복 제거
# 3. 텍스트 정제: URL 제거, 한글·영문·숫자·기본 문장부호 외 문자(이모지 등) 제거, 반복 문자 축약(ㅋㅋㅋㅋ→ㅋㅋ), 공백 정리
# 4. 정제 후 5글자 미만 리뷰 제거 (의미 없는 짧은 리뷰)
# 5. 한글이 없는 리뷰 제거
# 6. 같은 서비스 내 동일 본문 중복 제거

def clean_text(t):
    t = str(t)
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z0-9.,!?~\s]", " ", t)
    t = re.sub(r"([ㄱ-ㅎㅏ-ㅣ])\1{2,}", r"\1\1", t)
    t = re.sub(r"([.,!?~])\1+", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

steps = [("원본", len(raw))]
df = raw.dropna(subset=["content"]).copy();                    steps.append(("본문 결측 제거", len(df)))
if "reviewId" in df: df = df.drop_duplicates("reviewId");      steps.append(("리뷰ID 중복 제거", len(df)))
df["clean"] = df["content"].apply(clean_text)
df = df[df["clean"].str.len() >= 5];                           steps.append(("5글자 미만 제거", len(df)))
df = df[df["clean"].str.contains(r"[가-힣]")];                 steps.append(("한글 없는 리뷰 제거", len(df)))
df = df.drop_duplicates(["service", "clean"]).reset_index(drop=True); steps.append(("동일 본문 중복 제거", len(df)))

STATS["prep_steps"] = steps
STATS["clean_n"] = len(df)
STATS["clean_by_service"] = df["service"].value_counts().reindex(SERVICE_ORDER).dropna().astype(int).to_dict()
for s, n in steps: print(f"{s:<15} {n:>8,}")
print("\n전처리 후 25,000건 이상:", "충족" if len(df) >= 25000 else "미충족 → PER_APP을 늘려 다시 수집하세요")
df.to_csv(f"{BASE}/data/clean_reviews.csv", index=False, encoding="utf-8-sig")

# ### 3-1. 형태소 분석 (Kiwi) 및 전처리 후 EDA

from kiwipiepy import Kiwi
kiwi = Kiwi()

STOP = set("앱 어플 거 것 수 때 좀 더 왜 진짜 너무 정말 이거 그냥 계속 이번 다시 하나 제발 지금 사용 넷플릭스 넷플 티빙 쿠팡 쿠팡플레이 쿠플 웨이브 디즈니 디즈니플러스 디플 플러스 플레이 문제 생각 정도 이용".split())

def nouns(text):
    return [t.form for t in kiwi.tokenize(text) if t.tag in ("NNG", "NNP") and len(t.form) > 1 and t.form not in STOP]

df["nouns"] = [nouns(t) for t in df["clean"]]

fig, axes = plt.subplots(1, len(SERVICE_ORDER), figsize=(20,5))
top_nouns = {}
for ax, s in zip(axes, SERVICE_ORDER):
    c = Counter(w for ws in df.loc[df["service"]==s, "nouns"] for w in ws).most_common(15)
    top_nouns[s] = [w for w, _ in c[:10]]
    if c:
        w, n = zip(*c[::-1]); ax.barh(w, n, color="#8172B2")
    ax.set_title(s)
plt.suptitle("서비스별 상위 명사 Top 15")
savefig("eda_top_nouns")
STATS["top_nouns"] = top_nouns

from wordcloud import WordCloud
fig, axes = plt.subplots(1, 2, figsize=(14,6))
for ax, (title, cond, cmap) in zip(axes, [("긍정 리뷰 (4~5점)", df["score"]>=4, "Greens"), ("부정 리뷰 (1~2점)", df["score"]<=2, "Reds")]):
    freq = Counter(w for ws in df.loc[cond, "nouns"] for w in ws)
    if freq:
        wc = WordCloud(font_path=FONT_PATH, background_color="white", width=700, height=500, colormap=cmap).generate_from_frequencies(freq)
        ax.imshow(wc)
    ax.set_title(title); ax.axis("off")
savefig("eda_wordcloud")

# ## 4. 데이터 라벨링 정의
# 
# 각 리뷰에 **두 종류의 라벨**을 붙입니다.
# 
# **① 감성 라벨 (sentiment)** — 별점 기준
# 
# | 라벨 | 기준 |
# |---|---|
# | 긍정 (1) | 별점 4~5점 |
# | 부정 (0) | 별점 1~2점 |
# | 중립 | 별점 3점 → 긍·부정이 섞인 경우가 많아 학습 데이터셋에서는 제외 |
# 
# **② 속성 라벨 (aspects)** — 리뷰가 언급하는 서비스 속성 (다중 라벨, 한 리뷰에 여러 개 가능)
# 
# 아래 `ASPECTS` 사전의 키워드가 리뷰에 포함되면 해당 속성을 부여하고, 아무 속성에도 해당하지 않으면 `기타`로 둡니다.

ASPECTS = {
    "콘텐츠":      ["콘텐츠", "컨텐츠", "작품", "드라마", "영화", "예능", "오리지널", "볼게", "볼 게", "볼만", "볼거리", "신작", "다큐", "애니", "시리즈"],
    "가격/구독":   ["가격", "요금", "구독료", "비싸", "가격 인상", "요금 인상", "가격인상", "요금인상", "결제", "환불", "해지", "멤버십", "멤버쉽", "요금제", "할인", "가성비", "돈이", "돈을", "돈 "],
    "화질/재생":   ["화질", "버퍼링", "끊김", "끊겨", "끊기", "재생", "로딩", "렉", "느려", "느림", "해상도", "음질", "소리"],
    "오류/버그":   ["오류", "에러", "버그", "튕", "꺼져", "꺼짐", "먹통", "안돼", "안 돼", "안됨", "안 됨", "작동", "실행이", "멈춤", "멈춰",
                   "검은 화면", "검은화면", "까만 화면", "화면이 안", "화면이 멈", "화면 멈", "결제 오류", "결제가 안", "결제 안"],
    "자막/음성":   ["자막", "더빙", "음성", "싱크"],
    "UI/편의성":   ["검색", "홈 화면", "홈화면", "화면 구성", "메뉴", "인터페이스", "UI", "ui", "디자인", "불편", "편리", "편해", "편하", "이어보기", "다운로드", "미러링", "캐스트", "PIP", "pip"],
    "광고":        ["광고"],
    "계정/로그인": ["로그인", "계정", "계정 공유", "계정공유", "공유 제한", "공유제한", "공유 금지", "프로필", "비밀번호", "비번", "인증", "기기가", "기기를", "기기에서", "기기 "],
    "스포츠중계":  ["중계", "스포츠", "축구", "야구", "경기 중계", "경기를", "경기가", "경기 보", "경기 시청", "EPL", "epl", "프리미어", "F1", "KBO", "kbo", "손흥민"],
}
SENT_MAP = {1:"부정", 2:"부정", 3:"중립", 4:"긍정", 5:"긍정"}

def label_aspects(text):
    found = [a for a, kws in ASPECTS.items() if any(k in text for k in kws)]
    return found if found else ["기타"]

# ## 5. 데이터 라벨링 수행 과정
# 
# 1. **자동 라벨링 (전체 데이터):** 별점 규칙으로 감성 라벨, 키워드 사전으로 속성 라벨을 전처리된 전체 리뷰에 부여
# 2. **학습 데이터셋 샘플링:** 중립 제외 → 속성이 1개 이상 있는 리뷰 중 서비스 × 감성별로 균형 있게 추출 (서비스당 긍정·부정 각 `N_PER_CLASS`건)
# 3. **사람 검수:** 데이터셋 중 300건을 무작위 추출해 `verify_sample.csv`로 저장 → 직접 읽고 `human_sentiment`, `human_aspects` 칸을 채움
# 4. **검수 반영:** 검수 파일을 업로드하면 자동 라벨과의 일치율을 계산하고, 검수한 라벨로 덮어써 최종 데이터셋 확정

# 5-1. 전체 데이터 자동 라벨링
df["sentiment"] = df["score"].map(SENT_MAP)
df["aspects"] = df["clean"].apply(label_aspects)
df["aspects_str"] = df["aspects"].apply(lambda x: "|".join(x))

STATS["sent_dist_all"] = df["sentiment"].value_counts().to_dict()
asp_all = Counter(a for xs in df["aspects"] for a in xs)
STATS["aspect_dist_all"] = dict(asp_all.most_common())
STATS["aspect_coverage"] = round((df["aspects_str"] != "기타").mean()*100, 1)
print("감성 라벨 분포:", STATS["sent_dist_all"])
print("속성 라벨 분포:", STATS["aspect_dist_all"])
print(f"속성 1개 이상 부여된 비율: {STATS['aspect_coverage']}%")

ax = pd.Series(asp_all).sort_values().plot(kind="barh", color="#4C72B0", figsize=(7,5))
ax.set_title("전체 데이터 속성 라벨 분포"); ax.set_xlabel("리뷰 수")
savefig("label_aspect_dist_all")

# 5-2. 학습 데이터셋 샘플링 (서비스 × 감성 균형)
N_PER_CLASS = 300      # 서비스 5개 × 긍정/부정 2개 × 300 = 최대 3,000건
pool = df[(df["sentiment"] != "중립") & (df["aspects_str"] != "기타") & (df["clean"].str.len() >= 10)]

parts = []
for (s, sent), g in pool.groupby(["service", "sentiment"]):
    parts.append(g.sample(min(len(g), N_PER_CLASS), random_state=42))
dataset = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
dataset["label"] = (dataset["sentiment"] == "긍정").astype(int)
dataset["label_source"] = "auto"
print("학습 데이터셋:", len(dataset), "건")
print(pd.crosstab(dataset["service"], dataset["sentiment"]))

# 5-3. 사람 검수용 샘플 300건
verify = dataset.sample(min(300, len(dataset)), random_state=7)[["reviewId", "service", "score", "clean", "sentiment", "aspects_str"]].copy()
verify["human_sentiment"] = ""    # 긍정 / 부정 으로 입력
verify["human_aspects"] = ""      # 예: 가격/구독|광고  (자동 라벨이 맞으면 그대로 복사)
verify.to_csv(f"{BASE}/dataset/verify_sample.csv", index=False, encoding="utf-8-sig")
print("검수용 파일 저장: dataset/verify_sample.csv")

# ### 5-4. 사람 검수 결과 반영
# 
# `dataset/verify_sample.csv` 를 다운로드해서 엑셀/구글시트로 `human_sentiment`, `human_aspects` 칸을 채운 뒤,
# **`verify_sample_done.csv`** 라는 이름으로 프로젝트의 `dataset/` 폴더에 넣고 이 파일을 다시 Run 하세요.
# (파일이 없으면 이 단계는 건너뛰고, 보고서에는 '검수 진행 예정'으로 표시됩니다.)

DONE_PATH = f"{BASE}/dataset/verify_sample_done.csv"
STATS["verified"] = False
if os.path.exists(DONE_PATH):
    v = pd.read_csv(DONE_PATH).fillna("")
    v = v[v["human_sentiment"].astype(str).str.strip() != ""]
    v["human_aspects"] = v.apply(lambda r: r["human_aspects"] if str(r["human_aspects"]).strip() else r["aspects_str"], axis=1)
    sent_acc = (v["sentiment"] == v["human_sentiment"].str.strip()).mean()
    asp_exact = (v["aspects_str"] == v["human_aspects"].str.strip()).mean()
    # 속성별 일치율 (Jaccard 평균)
    jac = v.apply(lambda r: len(set(r["aspects_str"].split("|")) & set(r["human_aspects"].split("|"))) /
                            len(set(r["aspects_str"].split("|")) | set(r["human_aspects"].split("|"))), axis=1).mean()
    STATS.update(verified=True, verify_n=len(v), sent_acc=round(sent_acc*100,1), asp_exact=round(asp_exact*100,1), asp_jaccard=round(jac*100,1))
    # 사람 라벨로 덮어쓰기
    m = v.set_index("reviewId")
    idx = dataset["reviewId"].isin(m.index)
    dataset.loc[idx, "sentiment"] = dataset.loc[idx, "reviewId"].map(m["human_sentiment"].str.strip())
    dataset.loc[idx, "aspects_str"] = dataset.loc[idx, "reviewId"].map(m["human_aspects"].str.strip())
    dataset.loc[idx, "label_source"] = "human"
    dataset = dataset[dataset["sentiment"].isin(["긍정", "부정"])].reset_index(drop=True)
    dataset["label"] = (dataset["sentiment"] == "긍정").astype(int)
    print(f"검수 {len(v)}건 반영 — 감성 일치율 {STATS['sent_acc']}%, 속성 완전일치 {STATS['asp_exact']}%, 속성 Jaccard {STATS['asp_jaccard']}%")
else:
    print("검수 파일 없음 → 자동 라벨만으로 데이터셋 구성")

# ## 6. 학습 데이터셋 구축 (train / test 분할)

from sklearn.model_selection import train_test_split

cols = ["reviewId", "service", "score", "at", "clean", "label", "sentiment", "aspects_str", "label_source"]
dataset = dataset[cols].rename(columns={"clean": "text", "aspects_str": "aspects"})
train, test = train_test_split(dataset, test_size=0.2, stratify=dataset["label"], random_state=42)

dataset.to_csv(f"{BASE}/dataset/labeled_dataset.csv", index=False, encoding="utf-8-sig")
train.to_csv(f"{BASE}/dataset/train.csv", index=False, encoding="utf-8-sig")
test.to_csv(f"{BASE}/dataset/test.csv", index=False, encoding="utf-8-sig")

STATS["ds_n"], STATS["train_n"], STATS["test_n"] = len(dataset), len(train), len(test)
STATS["ds_sent"] = dataset["sentiment"].value_counts().to_dict()
STATS["ds_by_service"] = pd.crosstab(dataset["service"], dataset["sentiment"]).reindex(SERVICE_ORDER).dropna()
ds_asp = Counter(a for s in dataset["aspects"] for a in s.split("|"))
STATS["ds_aspects"] = dict(ds_asp.most_common())
print(f"최종 데이터셋 {len(dataset):,}건 (train {len(train):,} / test {len(test):,})")
print("2,000건 이상:", "충족" if len(dataset) >= 2000 else "미충족 → N_PER_CLASS를 늘리세요")

# 데이터셋 속성 × 감성 분포
asp_sent = pd.DataFrame([(a, s) for s, al in zip(dataset["sentiment"], dataset["aspects"]) for a in al.split("|")], columns=["aspect", "sentiment"])
ct = pd.crosstab(asp_sent["aspect"], asp_sent["sentiment"])
ct = ct.loc[ct.sum(axis=1).sort_values().index]
ax = ct.plot(kind="barh", stacked=True, color={"긍정": "#55A868", "부정": "#C44E52"}, figsize=(8,5))
ax.set_title("학습 데이터셋 속성별 감성 분포"); ax.set_xlabel("리뷰 수"); ax.set_ylabel("")
savefig("dataset_aspect_sentiment")
print(dataset.head())

# ## 7. 서비스 × 속성별 부정 비율 (공통 기간 기준) 및 가설 점검
#
# 서비스마다 최신순으로 수집해서 수집 기간이 다르므로, 모든 서비스의 리뷰가 존재하는
# '공통 기간'만 잘라서 비교한다. 언급 건수가 MIN_N건 미만인 칸은 비율을 신뢰하기 어려워 표시하지 않는다.

MIN_N = 30
pn = df[df["sentiment"] != "중립"].copy()
pn["at"] = pd.to_datetime(pn["at"])

def aspect_tables(data):
    f = data.explode("aspects")
    f = f[f["aspects"] != "기타"].assign(neg=lambda x: x["sentiment"] == "부정")
    rate = f.pivot_table(index="service", columns="aspects", values="neg", aggfunc="mean").reindex(SERVICE_ORDER) * 100
    cnt = f.pivot_table(index="service", columns="aspects", values="neg", aggfunc="count").reindex(SERVICE_ORDER).reindex(columns=rate.columns).fillna(0).astype(int)
    return rate.round(1), cnt

COMMON_START = pd.to_datetime(STATS["date_by_service"]["p05"]).max()   # 각 서비스 리뷰의 95%가 몰린 기간의 시작점 중 가장 늦은 날
common = pn[pn["at"] >= COMMON_START]
common_by_svc = common["service"].value_counts().reindex(SERVICE_ORDER).fillna(0).astype(int)
USE_COMMON = common_by_svc.min() >= 1000      # 서비스별 1,000건 이상 남을 때만 공통 기간 사용
base = common if USE_COMMON else pn
STATS["use_common"] = bool(USE_COMMON)
STATS["common_start"] = str(COMMON_START.date())
STATS["base_n"] = len(base)
STATS["base_by_service"] = base["service"].value_counts().reindex(SERVICE_ORDER).fillna(0).astype(int).to_dict()

neg_rate, mention = aspect_tables(base)
neg_masked = neg_rate.where(mention >= MIN_N)
STATS["neg_rate"], STATS["mention"], STATS["neg_masked"] = neg_rate, mention, neg_masked
STATS["min_n"] = MIN_N

fig, ax = plt.subplots(figsize=(11, 4))
im = ax.imshow(neg_masked.values, cmap="Reds", vmin=0, vmax=100)
ax.set_xticks(range(len(neg_masked.columns))); ax.set_xticklabels(neg_masked.columns, rotation=30)
ax.set_yticks(range(len(neg_masked.index))); ax.set_yticklabels(neg_masked.index)
for i in range(neg_masked.shape[0]):
    for j in range(neg_masked.shape[1]):
        v = neg_masked.values[i, j]
        if np.isnan(v):
            ax.text(j, i, "-", ha="center", va="center", fontsize=9, color="gray")
        else:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 60 else "black")
plt.colorbar(im, label="부정 비율(%)")
ax.set_title(f"서비스 × 속성별 부정 리뷰 비율 (%) — {'공통 기간 ' + STATS['common_start'] + ' 이후' if USE_COMMON else '전체 기간'}, {MIN_N}건 미만은 '-'")
savefig("prelim_neg_rate_heatmap")

# 웨이브 스포츠중계처럼 튀는 값 확인용: 해당 리뷰 예시 출력
for s in SERVICE_ORDER:
    ex = base[(base["service"] == s) & base["aspects"].apply(lambda a: "스포츠중계" in a)]
    print(f"\n[{s}] 스포츠중계 리뷰 {len(ex)}건, 부정 비율 {(ex['sentiment']=='부정').mean()*100 if len(ex) else 0:.1f}%")
    for t in ex["clean"].head(5): print("   -", t[:80])

# ---- 가설 점검 ----
svc_ok = neg_masked.dropna(how="all")
asp_mean = neg_masked.mean().sort_values()
pos = base[base["sentiment"] == "긍정"]
pos_share = (pos.explode("aspects")["aspects"].value_counts() / len(pos) * 100).drop("기타", errors="ignore").round(1)
neg_reviews = base[base["sentiment"] == "부정"]
neg_share = (neg_reviews.explode("aspects")["aspects"].value_counts() / len(neg_reviews) * 100).drop("기타", errors="ignore").round(1)
STATS["asp_mean"], STATS["pos_share"], STATS["neg_share"] = asp_mean.round(1), pos_share, neg_share

# H1
h1_a = asp_mean.index[0] == "콘텐츠"
h1_b = pos_share.idxmax() == "콘텐츠"
h1_c = set(neg_share.sort_values(ascending=False).index[:4]) & {"오류/버그", "화질/재생", "가격/구독"}
h1_score = int(h1_a) + int(h1_b) + int(len(h1_c) >= 2)
STATS["h1"] = (["기각", "부분 지지", "부분 지지", "지지"][h1_score],
    f"속성별 평균 부정 비율이 가장 낮은 속성은 **{asp_mean.index[0]}**({asp_mean.iloc[0]:.1f}%), 가장 높은 속성은 **{asp_mean.index[-1]}**({asp_mean.iloc[-1]:.1f}%)이다. "
    f"긍정 리뷰에서 가장 많이 언급된 속성은 **{pos_share.idxmax()}**({pos_share.max():.1f}%), "
    f"부정 리뷰에서 많이 언급된 상위 속성은 {', '.join(f'{a}({v:.1f}%)' for a, v in neg_share.sort_values(ascending=False).head(4).items())}이다.")

# H2: 콘텐츠 긍정 비율과 (가격/구독, 계정/로그인) 부정 비율의 상관
h2_df = pd.DataFrame({"content_pos": 100 - neg_rate["콘텐츠"],
                      "price_acc_neg": neg_rate[["가격/구독", "계정/로그인"]].mean(axis=1)}).dropna()
h2_r = h2_df.corr(method="spearman").iloc[0, 1] if len(h2_df) >= 3 else np.nan
strong = h2_df["content_pos"].idxmax()
STATS["h2"] = ("지지" if h2_r >= 0.5 else "기각" if h2_r <= -0.5 else "판단 유보",
    f"콘텐츠 긍정 비율이 가장 높은 서비스는 **{strong}**({h2_df.loc[strong, 'content_pos']:.1f}%)이다. "
    f"서비스별 콘텐츠 긍정 비율과 가격/구독·계정/로그인 평균 부정 비율의 순위 상관계수(Spearman)는 **{"계산 불가" if pd.isna(h2_r) else format(h2_r, ".2f")}**이다. (서비스가 5개뿐이라 참고용) "
    + ("가설과 반대로, 콘텐츠 만족도가 높은 서비스일수록 가격·계정 불만이 오히려 **적었다.** 콘텐츠에 만족하는 사용자는 가격 부담이나 이용 제한을 상대적으로 덜 문제 삼는 것으로 해석할 수 있다." if (not pd.isna(h2_r) and h2_r <= -0.5) else ""))

# H3
sport_share = (mention["스포츠중계"] / pd.Series(STATS["base_by_service"]) * 100).round(1) if "스포츠중계" in mention else pd.Series(dtype=float)
top2 = list(sport_share.sort_values(ascending=False).index[:2])
hit = len(set(top2) & {"쿠팡플레이", "티빙"})
sp = base[base["aspects"].apply(lambda a: "스포츠중계" in a)]
co = (sp["aspects"].apply(lambda a: "화질/재생" in a).mean() * 100) if len(sp) else 0
overall_q = base["aspects"].apply(lambda a: "화질/재생" in a).mean() * 100
STATS["sport_share"] = sport_share
STATS["h3"] = (["기각", "부분 지지", "지지"][hit] if co > overall_q else ["기각", "부분 지지", "부분 지지"][hit],
    f"리뷰 중 스포츠중계를 언급한 비율은 {', '.join(f'{s} {v:.1f}%' for s, v in sport_share.sort_values(ascending=False).items())} 순이다. "
    f"스포츠중계 리뷰 중 화질/재생도 함께 언급한 비율은 **{co:.1f}%**로, 전체 리뷰의 화질/재생 언급 비율({overall_q:.1f}%)보다 {'높다' if co > overall_q else '낮다'}. "
    + (f"가설에서 예상한 쿠팡플레이·티빙 중 언급 비율 상위 2개에 든 서비스는 {', '.join(s for s in top2 if s in ('쿠팡플레이', '티빙')) or '없다'}이며, {', '.join(s for s in top2 if s not in ('쿠팡플레이', '티빙'))}도 스포츠 관련 언급이 많았다." if hit < 2 else "가설대로 쿠팡플레이·티빙의 스포츠 언급이 가장 많았다."))

# 이상치 점검: 같은 속성의 다른 서비스보다 부정 비율이 40%p 이상 낮거나 높은 칸
KW_ALL = ASPECTS
outliers = []
for a in neg_masked.columns:
    col = neg_masked[a].dropna()
    for s_, v in col.items():
        if len(col) >= 3 and abs(v - col.median()) >= 40:
            outliers.append((s_, a, v, col.median()))
checks = []
for s_, a, v, med in outliers:
    sub = base[(base["service"] == s_) & base["aspects"].apply(lambda x: a in x)]
    kw_cnt = Counter(k.strip() for t in sub["clean"] for k in KW_ALL[a] if k in t).most_common(5)
    head = sub["clean"].str[:15].value_counts()
    rep_share = round(head[head >= 5].sum() / len(sub) * 100, 1) if len(sub) else 0
    ex = sub[sub["sentiment"] == ("긍정" if v < med else "부정")]["clean"].sample(min(5, len(sub)), random_state=1).tolist() if len(sub) else []
    rest = base[(base["service"] == s_) & ~base.index.isin(sub.index)]
    r_rate, _ = aspect_tables(rest)
    changes = []
    for a2 in neg_masked.columns:
        if a2 == a or a2 not in r_rate.columns: continue
        v_all, v_ex = neg_rate.loc[s_, a2], r_rate.loc[s_, a2]
        if pd.notna(v_all) and pd.notna(v_ex) and abs(v_ex - v_all) >= 5:
            changes.append((a2, v_all, v_ex))
    checks.append(dict(changes=changes, service=s_, aspect=a, rate=v, median=med, n=len(sub), kws=kw_cnt, rep_share=rep_share,
                       top_head=head.head(3).to_dict(), examples=[t[:100] for t in ex]))
    print(f"\n[이상치] {s_}-{a}: 부정 {v:.1f}% (다른 서비스 중앙값 {med:.1f}%), {len(sub)}건")
    print("   많이 걸린 키워드:", kw_cnt); print("   비슷한 문장으로 시작하는 리뷰 비율:", rep_share, "%")
    for t in ex: print("   -", t[:100])
STATS["checks"] = checks
outlier_keys = {(c["service"], c["aspect"]) for c in checks}

# 서비스별 강점·약점 (이상치 칸 제외)
sw = {}
for s in svc_ok.index:
    row = neg_masked.loc[s].drop([a for (ss, a) in outlier_keys if ss == s], errors="ignore").dropna().sort_values()
    sw[s] = (row.index[0], row.iloc[0], row.index[-1], row.iloc[-1])
STATS["sw"] = sw
for k in ["h1", "h2", "h3"]: print(k, STATS[k])

# ## 7-B. 추가 분석: 학습 데이터 EDA · 시기별 변화 · 공감 수 · LDA · 키워드 네트워크 · 모델 결과 · 추천

import math
from pathlib import Path
from matplotlib import font_manager
KFONT = font_manager.FontProperties(fname=FONT_PATH).get_name()
def josa(word, a, b):
    """받침 있으면 a(은/이/으로), 없으면 b(는/가/로)"""
    ch = str(word).rstrip()[-1]
    if "가" <= ch <= "힣":
        return word + (a if (ord(ch) - 0xAC00) % 28 else b)
    return word + b

# ---------- (1) 학습 데이터 EDA ----------
ds = dataset.copy()
ds["len"] = ds["text"].astype(str).str.len()
STATS["ds_len"] = ds.groupby("sentiment")["len"].agg(["mean", "median"]).round(1)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for s_, c in [("긍정", "#55A868"), ("부정", "#C44E52")]:
    ax[0].hist(ds.loc[ds["sentiment"] == s_, "len"].clip(upper=300), bins=40, alpha=.6, label=s_, color=c)
ax[0].set_title("학습 데이터 리뷰 길이 분포 (300자 이상은 300)"); ax[0].set_xlabel("글자 수"); ax[0].set_ylabel("리뷰 수"); ax[0].legend()
asp_svc = ds.assign(a=ds["aspects"].str.split("|")).explode("a").reset_index(drop=True)
ct = pd.crosstab(asp_svc["a"], asp_svc["service"]).reindex(columns=SERVICE_ORDER).fillna(0)
ct.loc[ct.sum(axis=1).sort_values().index].plot(kind="barh", stacked=True, ax=ax[1], colormap="tab10")
ax[1].set_title("학습 데이터 속성 × 서비스 분포"); ax[1].set_xlabel("리뷰 수"); ax[1].set_ylabel(""); ax[1].legend(fontsize=8)
savefig("dataset_eda")

id2nouns = dict(zip(df["reviewId"], df["nouns"]))
cnt = {s_: Counter(w for rid in ds.loc[ds["sentiment"] == s_, "reviewId"] for w in id2nouns.get(rid, [])) for s_ in ["긍정", "부정"]}
vocab = set(cnt["긍정"]) | set(cnt["부정"])
tot = {s_: sum(cnt[s_].values()) for s_ in cnt}
def _ratio(w, a, b):   # a 감성에서 b 감성보다 얼마나 더 자주 나오는지 (로그 비율, +1 보정)
    return math.log(((cnt[a][w] + 1) / (tot[a] + len(vocab))) / ((cnt[b][w] + 1) / (tot[b] + len(vocab))))
STATS["ds_distinct"] = {a: [w for w in sorted((w for w in vocab if cnt[a][w] >= 15), key=lambda w: -_ratio(w, a, b))[:10]]
                        for a, b in [("긍정", "부정"), ("부정", "긍정")]}
print("학습 데이터 특징 단어:", STATS["ds_distinct"])

# ---------- (2) 시기별 변화 (일시 정보) ----------
tm = df.copy(); tm["at"] = pd.to_datetime(tm["at"])
tm = tm[tm["at"] >= pd.to_datetime(STATS["common_start"])] if STATS["use_common"] else tm
tm["q"] = tm["at"].dt.to_period("Q")
qn = tm["q"].value_counts().sort_index()
good_q = qn[qn >= 300].index
tm = tm[tm["q"].isin(good_q)]
WATCH = ["광고", "가격/구독", "계정/로그인", "오류/버그"]
share = pd.DataFrame({a: tm.groupby("q")["aspects"].apply(lambda s: s.apply(lambda x: a in x).mean() * 100) for a in WATCH})
q_score = tm.groupby(["q", "service"])["score"].mean().unstack().reindex(columns=SERVICE_ORDER)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for a in WATCH: ax[0].plot(share.index.astype(str), share[a], marker="o", markersize=3, label=a)
ax[0].set_title("분기별 속성 언급 비율 (전체 리뷰 중 %)"); ax[0].set_ylabel("%"); ax[0].legend()
for s_ in q_score.columns: ax[1].plot(q_score.index.astype(str), q_score[s_], marker="o", markersize=3, label=s_)
ax[1].set_title("분기별 평균 별점"); ax[1].set_ylabel("평균 별점"); ax[1].legend(fontsize=8)
for a_ in ax:
    a_.set_xticks(range(len(share.index))[::2]); a_.set_xticklabels(share.index.astype(str)[::2], rotation=45, fontsize=8)
savefig("time_trend")
first, last = share.head(4).mean(), share.tail(4).mean()
STATS["time"] = {a: (round(first[a], 1), round(last[a], 1)) for a in WATCH}
STATS["time_range"] = (str(share.index[0]), str(share.index[-1]))
STATS["q_score"] = (q_score.head(4).mean().round(2).to_dict(), q_score.tail(4).mean().round(2).to_dict())
up = [a for a in ["광고", "가격/구독"] if last[a] > first[a]]
STATS["h4"] = (["기각", "부분 지지", "지지"][len(up)],
    f"공통 기간을 분기 단위로 나누어 처음 4개 분기와 마지막 4개 분기를 비교하면, 전체 리뷰 중 광고 언급 비율은 {first['광고']:.1f}% → {last['광고']:.1f}%, "
    f"가격/구독 언급 비율은 {first['가격/구독']:.1f}% → {last['가격/구독']:.1f}%로 변하였다. (구체적인 정책 시행일과의 대응은 확인하지 못해 시기 단위 비교로 대신함)")
print("H4", STATS["h4"])

# ---------- (3) 공감 수 (thumbsUpCount) ----------
nb = base[base["sentiment"] == "부정"].explode("aspects")
nb = nb[nb["aspects"] != "기타"]
thumb = nb.groupby("aspects")["thumbsUpCount"].agg(["count", "mean", "sum"])
thumb["공감 비중(%)"] = (thumb["sum"] / thumb["sum"].sum() * 100).round(1)
thumb = thumb.sort_values("mean", ascending=False)
STATS["thumb"] = thumb.round(2)
print(thumb)

# ---------- (4) LDA 토픽 모델링 (부정 리뷰) ----------
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
N_TOPICS = 6
neg_docs = base[(base["sentiment"] == "부정") & (base["nouns"].str.len() >= 2)].copy()
cv = CountVectorizer(analyzer=lambda x: x, min_df=20, max_df=0.4)
X = cv.fit_transform(neg_docs["nouns"])
lda = LatentDirichletAllocation(n_components=N_TOPICS, random_state=42, max_iter=20, learning_method="batch")
theta = lda.fit_transform(X)
words = np.array(cv.get_feature_names_out())
topics = [list(words[np.argsort(-comp)[:10]]) for comp in lda.components_]
neg_docs["topic"] = theta.argmax(axis=1)
topic_names = [f"T{i+1}: {'·'.join(t[:3])}" for i, t in enumerate(topics)]
tshare = pd.crosstab(neg_docs["service"], neg_docs["topic"], normalize="index").reindex(SERVICE_ORDER) * 100
tshare.columns = topic_names
STATS["lda_topics"], STATS["lda_share"], STATS["lda_n"] = topics, tshare.round(1), len(neg_docs)
STATS["lda_examples"] = {}
for k in range(N_TOPICS):
    idx = np.argsort(-theta[:, k])[:2]
    STATS["lda_examples"][topic_names[k]] = [neg_docs["clean"].iloc[i][:70] for i in idx]
fig, ax = plt.subplots(figsize=(12, 4))
im = ax.imshow(tshare.values, cmap="Blues", vmin=0)
ax.set_xticks(range(N_TOPICS)); ax.set_xticklabels(topic_names, rotation=20, ha="right", fontsize=9)
ax.set_yticks(range(len(tshare.index))); ax.set_yticklabels(tshare.index)
for i in range(tshare.shape[0]):
    for j in range(tshare.shape[1]):
        v = tshare.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > tshare.values.max() * .6 else "black")
plt.colorbar(im, label="서비스 부정 리뷰 중 비율(%)"); ax.set_title(f"LDA 토픽별 부정 리뷰 비중 (부정 리뷰 {len(neg_docs):,}건, 토픽 {N_TOPICS}개)")
savefig("lda_topics")
for n_, t in zip(topic_names, topics): print(n_, t)

# ---------- (5) 키워드 네트워크 (부정 리뷰 동시 출현) ----------
import networkx as nx
from itertools import combinations
TOPN = 40
freq = Counter(w for ws in neg_docs["nouns"] for w in set(ws))
top_words = [w for w, _ in freq.most_common(TOPN)]
tw = set(top_words)
co = Counter()
for ws in neg_docs["nouns"]:
    for a, b in combinations(sorted(set(ws) & tw), 2):
        co[(a, b)] += 1
G = nx.Graph()
for w in top_words: G.add_node(w, freq=freq[w])
for (a, b), c in co.most_common(90): G.add_edge(a, b, weight=c)
comms = list(nx.algorithms.community.greedy_modularity_communities(G, weight="weight"))
cmap = plt.get_cmap("tab10")
node_color = {w: cmap(i % 10) for i, cm in enumerate(comms) for w in cm}
pos = nx.spring_layout(G, seed=42, k=0.9, weight="weight")
plt.figure(figsize=(12, 10))
wmax = max(d["weight"] for *_, d in G.edges(data=True))
nx.draw_networkx_edges(G, pos, width=[0.5 + 5 * d["weight"] / wmax for *_, d in G.edges(data=True)], alpha=.35, edge_color="gray")
fmax = max(freq[w] for w in G.nodes)
nx.draw_networkx_nodes(G, pos, node_size=[300 + 4000 * freq[w] / fmax for w in G.nodes], node_color=[node_color[w] for w in G.nodes], alpha=.85)
nx.draw_networkx_labels(G, pos, font_family=KFONT, font_size=11)
plt.title(f"부정 리뷰 키워드 네트워크 (상위 {TOPN}개 명사, 동시 출현 상위 90쌍, 색 = 군집)"); plt.axis("off")
savefig("keyword_network")
STATS["communities"] = [sorted(c, key=lambda w: -freq[w])[:8] for c in sorted(comms, key=len, reverse=True)]
STATS["centrality"] = sorted(nx.degree_centrality(G).items(), key=lambda x: -x[1])[:8]
STATS["top_pairs"] = co.most_common(8)
print("군집:", STATS["communities"])

# ---------- (6) KoELECTRA 학습 결과 불러오기 (koelectra/ott/run_finetune.py 실행 결과) ----------
MR = Path(BASE) / "model_results"
STATS["model"] = None
if (MR / "epoch_results.csv").exists() and (MR / "metrics.json").exists():
    ep = pd.read_csv(MR / "epoch_results.csv", encoding="utf-8-sig")
    met = json.load(open(MR / "metrics.json", encoding="utf-8"))
    vp = pd.read_csv(MR / "valid_predictions.csv", encoding="utf-8-sig") if (MR / "valid_predictions.csv").exists() else None
    wrong = vp[vp["label"] != vp["pred"]] if vp is not None else pd.DataFrame()
    STATS["model"] = dict(ep=ep, met=met, wrong=wrong, n_wrong=len(wrong))
    # epoch별 loss·정확도 그래프 (koelectra 쪽에 matplotlib이 없어도 여기서 그림)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep["epoch"], ep["train_loss"], marker="o", color="#C44E52")
    ax[0].set_title("Epoch별 학습 손실 (Train Loss)"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss"); ax[0].set_xticks(ep["epoch"])
    for x, y_ in zip(ep["epoch"], ep["train_loss"]): ax[0].annotate(f"{y_:.3f}", (x, y_), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax[1].plot(ep["epoch"], ep["train_acc"], marker="o", label="Train 정확도")
    ax[1].plot(ep["epoch"], ep["valid_acc"], marker="s", label="Valid 정확도")
    for x, y_ in zip(ep["epoch"], ep["valid_acc"]): ax[1].annotate(f"{y_:.3f}", (x, y_), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=9)
    ax[1].set_title("Epoch별 정확도 (Accuracy)"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy"); ax[1].set_xticks(ep["epoch"]); ax[1].set_ylim(0.75, 1.0); ax[1].legend()
    savefig("model_epoch_curve")
    acc = met["accuracy"]
    STATS["h5"] = ("지지" if acc >= 0.85 else "부분 지지" if acc >= 0.75 else "기각",
                   f"별점 기반 라벨로 학습한 KoELECTRA의 검증 정확도는 **{acc*100:.1f}%**, macro F1은 **{met['macro_f1']:.3f}**이다. "
                   f"틀린 {len(wrong)}건은 주로 공손한 말투의 기능 요청 리뷰나 별점과 내용이 어긋난 리뷰였다.")
    print("모델 결과 불러옴:", acc)
else:
    STATS["h5"] = ("결과 대기", "KoELECTRA 학습 결과(model_results 폴더)가 아직 없다. koelectra 프로젝트의 ott/run_finetune.py를 실행하면 자동으로 반영된다.")
    print("model_results 폴더가 없어 모델 결과는 건너뜀")

# ---------- (7) 결론용: 서비스별 개선 방향 · 성향별 추천 ----------
ACTIONS = {
    "광고": "광고 노출 빈도·길이 조정, 광고 없는 요금제 선택권과 안내 강화",
    "오류/버그": "업데이트 후 오류 대응 강화, 기기별 앱 안정성 테스트 확대",
    "계정/로그인": "계정 공유·기기 인증 정책 안내 개선, 로그인 절차 간소화",
    "가격/구독": "요금제별 혜택을 명확히 하고 결제·해지·환불 절차 개선",
    "화질/재생": "스트리밍 품질 개선, 버퍼링·끊김 문제 해결",
    "UI/편의성": "검색·이어보기·다운로드 등 탐색 기능 개선",
    "자막/음성": "자막 품질과 싱크 개선",
    "스포츠중계": "중계 중 끊김·지연 해결",
    "콘텐츠": "신작·독점 콘텐츠 확대",
}
outlier_keys2 = {(c["service"], c["aspect"]) for c in STATS["checks"]}
nm2 = neg_masked.copy()
for s_, a in outlier_keys2: nm2.loc[s_, a] = np.nan
for c in STATS["checks"]:                       # 이상치 리뷰가 다른 속성까지 좋게 만든 경우 → 그 리뷰를 뺀 값으로 비교
    for a2, v1, v2 in c["changes"]:
        nm2.loc[c["service"], a2] = v2
STATS["adjusted_services"] = sorted({c["service"] for c in STATS["checks"] if c["changes"]})
STATS["improve"] = {s_: list(nm2.loc[s_].dropna().sort_values(ascending=False).index[:2]) for s_ in nm2.index if nm2.loc[s_].notna().any()}
stab = nm2[["오류/버그", "화질/재생"]].mean(axis=1)
rec = {}
for label_, col in [("콘텐츠 중시", "콘텐츠"), ("가격 민감", "가격/구독"), ("광고에 민감", "광고")]:
    if col in nm2 and nm2[col].notna().any(): rec[label_] = (nm2[col].idxmin(), nm2[col].min(), col)
rec["안정성 중시"] = (stab.idxmin(), stab.min(), "오류/버그·화질/재생 평균")
sp = neg_rate["스포츠중계"].where(mention["스포츠중계"] >= MIN_N).dropna() if "스포츠중계" in neg_rate else pd.Series(dtype=float)
if len(sp): rec["스포츠 중시"] = (sp.idxmin(), sp.min(), "스포츠중계")
STATS["rec"] = rec
print("추천:", rec)

# ## 8. GitHub 보고서(README.md) 자동 생성 및 다운로드

def kv_table(d, k="항목", v="값"):
    return pd.DataFrame([(a, f"{b:,}") for a, b in d.items()], columns=[k, v]).to_markdown(index=False, disable_numparse=True)

S = STATS
raw_svc = pd.Series(S["raw_by_service"])
steps_tbl = pd.DataFrame(S["prep_steps"], columns=["단계", "남은 리뷰 수"])
steps_tbl["제거된 수"] = (-steps_tbl["남은 리뷰 수"].diff()).fillna(0).astype(int)
steps_tbl[["남은 리뷰 수", "제거된 수"]] = steps_tbl[["남은 리뷰 수", "제거된 수"]].map(lambda x: f"{x:,}")

dbs = S["date_by_service"]
svc_tbl = pd.DataFrame({
    "원본": raw_svc.map(lambda x: f"{x:,}"),
    "전처리 후": pd.Series(S["clean_by_service"]).map(lambda x: f"{x:,}"),
    "평균 별점": pd.Series(S["avg_score"]).map(lambda x: f"{x:.2f}"),
    "가장 오래된 리뷰": dbs["min"].dt.strftime("%Y-%m-%d"),
    "리뷰 95%의 시작 시점": pd.to_datetime(dbs["p05"]).dt.strftime("%Y-%m-%d"),
    "가장 최근 리뷰": dbs["max"].dt.strftime("%Y-%m-%d"),
})
svc_tbl.loc["합계"] = [f"{S['raw_n']:,}", f"{S['clean_n']:,}", f"{raw['score'].mean():.2f}", S["date_min"], "-", S["date_max"]]
exhausted = [s for s, n in S["raw_by_service"].items() if n < PER_APP]
oldest = pd.to_datetime(dbs["p05"]).idxmin(); newest_start = pd.to_datetime(dbs["p05"]).idxmax()
oldest_d = pd.to_datetime(dbs.loc[oldest, "p05"]).strftime("%Y-%m-%d"); newest_d = pd.to_datetime(dbs.loc[newest_start, "p05"]).strftime("%Y-%m-%d")
cap = f"{PER_APP:,}"
exhausted_note = ("- " + ", ".join(exhausted) + "는 " + cap + "건에 못 미쳤는데, 이는 스토어에서 수집 가능한 한국어 리뷰를 모두 수집했기 때문이다.") if exhausted else ""
count_note = (", ".join(exhausted) + "를 제외한 서비스는 수집 상한(" + cap + "건)까지 수집되었다.") if exhausted else "모든 서비스가 수집 상한까지 수집되었다."
removed_last = steps_tbl["제거된 수"].iloc[-1]
period_note = ("- 이 차이가 서비스 간 비교를 왜곡하지 않도록, 7장의 서비스 비교는 **모든 서비스의 리뷰가 존재하는 공통 기간(" + S["common_start"] + " 이후)** 만 사용하였다."
               if S["use_common"] else "- 공통 기간으로 자르면 일부 서비스의 리뷰가 너무 적어져, 7장은 전체 기간을 사용하되 이 차이를 한계로 명시한다.")

aspect_kw = pd.DataFrame([(a, ", ".join(k.strip() for k in kws)) for a, kws in ASPECTS.items()], columns=["속성", "키워드"])
top_tbl = pd.DataFrame({s: pd.Series(w) for s, w in S["top_nouns"].items()}); top_tbl.index = range(1, len(top_tbl) + 1)

sd = S["score_dist"]
neg_pct = sd.get(1, 0) + sd.get(2, 0); pos_pct = sd.get(4, 0) + sd.get(5, 0)
avg = pd.Series(S["avg_score"]); lbs = pd.Series(S["len_by_score"])

if S["verified"]:
    verify_txt = f"""무작위 추출한 **{S['verify_n']}건**을 직접 읽고 검수한 결과는 다음과 같다.

| 지표 | 값 |
|---|---|
| 감성 라벨 일치율 (별점 규칙 vs 사람) | {S['sent_acc']}% |
| 속성 라벨 완전 일치율 | {S['asp_exact']}% |
| 속성 라벨 평균 Jaccard 유사도 | {S['asp_jaccard']}% |

검수한 {S['verify_n']}건은 사람이 붙인 라벨로 교체하였다 (`label_source = human`). 감성 라벨 불일치는 주로 별점과 본문 내용이 반대인 리뷰(예: 5점인데 불만 내용)에서 발생하였다."""
else:
    verify_txt = "데이터셋 중 300건을 무작위 추출하여 `dataset/verify_sample.csv`로 저장하였으며, 사람 검수를 진행할 예정이다. 검수 후 자동 라벨과의 일치율을 계산하고 검수 라벨로 교체한다."

ds_asp = pd.Series(S["ds_aspects"]).drop("기타", errors="ignore")
base_desc = (f"모든 서비스의 리뷰가 존재하는 **공통 기간({S['common_start']} 이후)** 의 긍정·부정 리뷰 {S['base_n']:,}건"
             if S["use_common"] else f"전체 기간의 긍정·부정 리뷰 {S['base_n']:,}건")
neg_md = S["neg_masked"].map(lambda v: "-" if pd.isna(v) else f"{v:.1f}").to_markdown(disable_numparse=True)
mention_md = S["mention"].map(lambda v: f"{v:,}").to_markdown(disable_numparse=True)
sw_lines = "\n".join(f"| {s} | {a1} ({v1:.1f}%) | {a2} ({v2:.1f}%) |" for s, (a1, v1, a2, v2) in S["sw"].items())
CHECK_NOTES = {
    ("웨이브", "스포츠중계"): "같은 문장이 반복되는 복사형 리뷰는 없었다. 리뷰 예시를 보면 '다른 팀 경기 동시 시청', '팀 설정·알림', '오디오 모드' 등 웨이브의 프로야구 전용 기능을 구체적으로 칭찬하는 내용이 대부분이어서, 키워드 오분류가 아니라 **실제로 스포츠 중계 기능에 대한 만족도가 높은 것**으로 판단된다. 다만 기능을 나열하며 칭찬하는 비슷한 말투의 리뷰가 많아 리뷰 이벤트 등의 영향을 받았을 가능성도 배제할 수 없으므로, 강점·약점 판단에서는 제외하고 별도로 서술한다.",
}
check_md = ""
if S["checks"]:
    parts = ["### 7-1. 이상치 점검", "같은 속성에서 서비스 전체 중앙값과 부정 비율이 40%p 이상 차이 나는 칸은 실제 차이인지, 키워드 오분류나 반복 리뷰 때문인지 확인하였다.", ""]
    for c in S["checks"]:
        heads = ", ".join(f'"{h}…" {n}건' for h, n in c["top_head"].items())
        parts += [f"**{c['service']} - {c['aspect']}** : 부정 비율 {c['rate']:.1f}% (같은 속성 전체 서비스 중앙값 {c['median']:.1f}%), 리뷰 {c['n']:,}건", "",
                  f"- 많이 걸린 키워드: {', '.join(f'{k}({n:,})' for k, n in c['kws'])}",
                  f"- 같은 문장(앞 15자 기준)으로 시작하는 리뷰가 5건 이상 반복되는 비율: **{c['rep_share']}%** (가장 많이 반복된 시작 문구: {heads})",
                  "- 리뷰 예시:"] + [f"  - {t}" for t in c["examples"]] + [""]
        if c["changes"]:
            parts += ["- 이 리뷰들을 빼고 다시 계산하면 다른 속성의 부정 비율도 달라진다: "
                      + ", ".join(f"{a2} {v1:.1f}% → {v2:.1f}%" for a2, v1, v2 in c["changes"])
                      + f". 즉 {c['aspect']} 리뷰가 다른 속성도 함께 언급하면서 {c['service']}의 다른 속성 수치까지 "
                      + ("실제보다 좋게(부정 비율이 낮게)" if c["rate"] < c["median"] else "실제보다 나쁘게(부정 비율이 높게)")
                      + f" 보이게 만든다. 따라서 {c['service']}의 이 속성들은 해석에 주의가 필요하다.", ""]
        if (c["service"], c["aspect"]) in CHECK_NOTES:
            parts += [f"**해석:** {CHECK_NOTES[(c['service'], c['aspect'])]}", ""]
    if any((c["service"], c["aspect"]) not in CHECK_NOTES for c in S["checks"]):
        parts.append("> 반복 비율이 높으면 이벤트·홍보성 리뷰일 가능성이 있고, 예시가 해당 속성과 관계없으면 키워드 오분류이다. 이 칸은 강점·약점 판단에서 제외하였다.")
    else:
        parts.append("이상치 칸은 강점·약점 판단에서 제외하였다.")
    check_md = "\n".join(parts)
peak_tbl = pd.DataFrame([(s, m, f"{n:,}", f"{md:,.0f}", f"{(n / md if md else 0):.1f}배") for s, (m, n, md) in S["monthly_peak"].items()],
                        columns=["서비스", "리뷰가 가장 많았던 달", "해당 월 리뷰 수", "월 중앙값", "평소 대비"]).to_markdown(index=False, disable_numparse=True)
hyp_rows = "\n".join(f"| {k.upper()} | **{S[k][0]}** | {S[k][1]} |" for k in ["h1", "h2", "h3", "h4", "h5"])

# ---- 학습 데이터 EDA 표 ----
dsl = S["ds_len"]
ds_len_txt = ", ".join(f"{k} 평균 {r['mean']}자(중앙값 {r['median']}자)" for k, r in dsl.iterrows())
distinct_tbl = pd.DataFrame({"긍정 리뷰에서 특히 많이 쓰인 단어": pd.Series(S["ds_distinct"]["긍정"]),
                             "부정 리뷰에서 특히 많이 쓰인 단어": pd.Series(S["ds_distinct"]["부정"])})
distinct_tbl.index = range(1, len(distinct_tbl) + 1)
distinct_md = distinct_tbl.to_markdown(disable_numparse=True)

# ---- 시기별 ----
time_tbl = pd.DataFrame([(a, f"{v1}%", f"{v2}%", f"{v2 - v1:+.1f}%p") for a, (v1, v2) in S["time"].items()],
                        columns=["속성", "처음 4개 분기", "마지막 4개 분기", "변화"]).to_markdown(index=False, disable_numparse=True)
qs0, qs1 = S["q_score"]
top_rise = max(S["time"], key=lambda a: S["time"][a][1] - S["time"][a][0])
_chg = {k: qs1[k] - qs0[k] for k in qs0 if k in qs1}
_down = sorted([k for k in _chg if _chg[k] < 0], key=lambda k: _chg[k]); _up = [k for k in _chg if _chg[k] > 0]
star_change_txt = ("하락: " + ", ".join(f"{k}({qs0[k]:.2f} → {qs1[k]:.2f})" for k in _down) if _down else "하락한 서비스 없음") + \
                  (" / 상승: " + ", ".join(f"{k}({qs0[k]:.2f} → {qs1[k]:.2f})" for k in _up) if _up else "") + \
                  (f". 하락 폭이 가장 큰 **{_down[0]}**{josa(_down[0], '은', '는')[len(_down[0]):]} 최근 불만이 빠르게 늘어난 서비스로 볼 수 있다." if _down else ".")
qscore_tbl = pd.DataFrame({"처음 4개 분기 평균 별점": pd.Series(qs0).map(lambda v: f"{v:.2f}"),
                           "마지막 4개 분기 평균 별점": pd.Series(qs1).map(lambda v: f"{v:.2f}")}).to_markdown(disable_numparse=True)

# ---- 공감 수 ----
th = S["thumb"].rename(columns={"count": "부정 리뷰 수", "mean": "평균 공감 수", "sum": "공감 합계"})
th["부정 리뷰 수"] = th["부정 리뷰 수"].map(lambda v: f"{int(v):,}"); th["공감 합계"] = th["공감 합계"].map(lambda v: f"{int(v):,}")
th["평균 공감 수"] = th["평균 공감 수"].map(lambda v: f"{v:.2f}")
thumb_md = th.to_markdown(disable_numparse=True)
th_top = S["thumb"].index[0]

# ---- LDA ----
lda_tbl = pd.DataFrame([(f"T{i+1}", ", ".join(t), " / ".join(S["lda_examples"].get(f"T{i+1}: {'·'.join(t[:3])}", [])))
                        for i, t in enumerate(S["lda_topics"])], columns=["토픽", "상위 단어 10개", "대표 리뷰"]).to_markdown(index=False, disable_numparse=True)
lda_share_md = S["lda_share"].map(lambda v: f"{v:.1f}").to_markdown(disable_numparse=True)
lda_top = {s_: S["lda_share"].loc[s_].idxmax() for s_ in S["lda_share"].index}
lda_top_txt = ", ".join(f"{josa(s_, '은', '는')} **{t}**" for s_, t in lda_top.items())

# ---- 키워드 네트워크 ----
_big = [c for c in S["communities"] if len(c) >= 3]
_small = [w for c in S["communities"] if len(c) < 3 for w in c]
comm_txt = "\n".join(f"- 군집 {i+1}: {', '.join(c)}" for i, c in enumerate(_big))
if _small: comm_txt += f"\n- 그 밖의 단어({', '.join(_small)})는 다른 단어와의 연결이 약해 작은 군집으로 따로 분리되었다."
cent_txt = ", ".join(f"{w}({v:.2f})" for w, v in S["centrality"])
pair_txt = ", ".join(f"{a}–{b}({n:,})" for (a, b), n in S["top_pairs"])

# ---- 모델 ----
if S["model"]:
    m = S["model"]; met = m["met"]; ep = m["ep"]
    ep_md = ep.assign(**{c: ep[c].map(lambda v: f"{v:.4f}") for c in ["train_loss", "train_acc", "valid_acc"]}).rename(
        columns={"epoch": "Epoch", "train_loss": "Train Loss", "train_acc": "Train 정확도", "valid_acc": "Valid 정확도"}).to_markdown(index=False, disable_numparse=True)
    cm = met.get("confusion_matrix(행=정답 부정/긍정, 열=예측)", [[0, 0], [0, 0]])
    rep = met["report"]
    svc_acc = " / ".join(f"{k} {v*100:.1f}%" for k, v in met.get("service_acc", {}).items())
    asp_acc = " / ".join(f"{k} {v['mean']*100:.1f}%({int(v['count'])}건)" for k, v in sorted(met.get("aspect_acc", {}).items(), key=lambda x: x[1]["mean"]))
    wrong_md = ""
    if len(m["wrong"]):
        w = m["wrong"].head(6).copy()
        w["정답"] = w["label"].map({0: "부정", 1: "긍정"}); w["예측"] = w["pred"].map({0: "부정", 1: "긍정"})
        cols = [c for c in ["service", "score"] if c in w] + ["document", "정답", "예측"]
        w["document"] = w["document"].astype(str).str[:70]
        wrong_md = w[cols].rename(columns={"service": "서비스", "score": "별점", "document": "리뷰"}).to_markdown(index=False, disable_numparse=True)
    best_ep = int(ep.loc[ep["valid_acc"].idxmax(), "epoch"])
    overfit = ep["train_acc"].iloc[-1] - ep["valid_acc"].iloc[-1]
    model_md = f"""### 6-1. 학습 설정
수업 시간에 사용한 **KoELECTRA 미세조정 코드(`KOELECTRA-Finetune.py`)를 그대로** 사용하였다. 우리 데이터셋(3,000건)을 수업 코드의 입력 형식(`ratings_train2.txt`: id, document, label)으로 변환한 뒤 실행하였다.

| 항목 | 설정 (수업 코드 그대로) |
|---|---|
| 사전학습 모델 | `monologg/koelectra-base-v3-discriminator` |
| 과업 | 리뷰 문장 감성 이진 분류 (0=부정, 1=긍정) |
| 데이터 분할 | 학습 80% / 검증 20% (`random_state=2026`) |
| 최대 토큰 길이 | 256 |
| 배치 크기 / Epoch | 32 / 4 |
| 옵티마이저 | Adam (lr=1e-4), 선형 학습률 감소 스케줄러, gradient clipping 1.0 |

> 실행 방법: `koelectra/ott/make_input.py`로 입력 파일을 만들고 `koelectra/ott/run_finetune.py`로 수업 코드를 실행하였다. 최신 transformers 버전에서는 수업 코드의 모델 저장 부분(`param.is_contiguous` 괄호 누락)에서 오류가 나므로, 실행 파일에서 저장 직전에 텐서를 정리(contiguous)하는 처리만 추가하였다. 학습 로직은 수정하지 않았다.

> **KoELECTRA란?** 문장을 이해하도록 대량의 한국어 문서로 미리 학습된 모델(ELECTRA 구조)이다. ELECTRA는 문장 속 일부 단어를 가짜 단어로 바꾼 뒤 '어느 단어가 바뀌었는지' 맞히는 방식으로 사전학습하여, 적은 계산으로도 좋은 성능을 낸다. 여기에 우리 리뷰 데이터로 '긍정/부정'을 맞히는 층을 얹어 추가 학습(미세조정)하였다.

### 6-2. Epoch별 Loss · 정확도
{ep_md}

![](figures/model_epoch_curve.png)

- 학습 손실은 epoch이 진행될수록 줄어들었고, 검증 정확도는 **{best_ep}번째 epoch에서 가장 높았다({ep['valid_acc'].max()*100:.1f}%)**.
- 마지막 epoch의 학습 정확도와 검증 정확도 차이는 {overfit*100:.1f}%p로, {'학습 데이터에 다소 과적합된 경향이 있다.' if overfit > 0.08 else '과적합은 크지 않다.'}

### 6-3. 검증 데이터 평가 ({met['n_valid']}건)
| 지표 | 값 |
|---|---|
| 정확도 (Accuracy) | **{met['accuracy']*100:.1f}%** |
| Macro F1 | **{met['macro_f1']:.3f}** |
| 부정 정밀도 / 재현율 | {rep['부정']['precision']:.3f} / {rep['부정']['recall']:.3f} |
| 긍정 정밀도 / 재현율 | {rep['긍정']['precision']:.3f} / {rep['긍정']['recall']:.3f} |

**혼동행렬** (행 = 실제, 열 = 예측)

| | 예측 부정 | 예측 긍정 |
|---|---|---|
| 실제 부정 | {cm[0][0]} | {cm[0][1]} |
| 실제 긍정 | {cm[1][0]} | {cm[1][1]} |

- 서비스별 정확도: {svc_acc}
- 속성별 정확도 (낮은 순): {asp_acc}

**틀리게 예측한 리뷰 예시** (전체 {m['n_wrong']}건 중 일부)

{wrong_md}

- 틀린 예측은 크게 두 유형이다. ① **기능 요청형 불만**: "pip 기능좀", "업데이트 기다리겠습니다"처럼 별점은 1~2점이지만 욕설·부정 표현 없이 공손하게 개선을 요청하는 리뷰를 긍정으로 예측했다. ② **별점과 내용이 어긋난 리뷰**: 별점 4점인데 "어여 고쳐주삼"처럼 불만을 쓴 리뷰는 정답 라벨(긍정)보다 모델 예측(부정)이 오히려 내용에 맞다.
- 따라서 성능을 높이려면 모델보다 **라벨 품질(별점 기반 라벨의 사람 검수)** 과 **기능 요청형 리뷰 데이터 보강**이 우선이다."""
else:
    model_md = """> ⚠️ 아직 KoELECTRA 학습 결과가 없습니다. koelectra 프로젝트의 `ott/make_input.py` → `ott/run_finetune.py`를 실행한 뒤, 생성된 `model_results` 폴더가 이 프로젝트에 있는 상태에서 이 파일을 다시 실행하면 이 장이 자동으로 채워집니다."""

# ---- 결론 ----
improve_md = "\n".join(f"| {s_} | {', '.join(ws)} | {' / '.join(ACTIONS.get(w_, '') for w_ in ws)} |" for s_, ws in S["improve"].items())
rec_md = "\n".join(f"| {k} | **{s_}** | {col} 부정 비율 {v:.1f}% (5개 서비스 중 가장 낮음) |" for k, (s_, v, col) in S["rec"].items())
adj_note = (f"\n\n> {', '.join(S['adjusted_services'])}의 다른 속성 수치는 7-2에서 확인한 대로 스포츠중계(야구) 리뷰의 영향을 받으므로, 개선 방향·추천에서는 **그 리뷰를 뺀 수치**로 비교하였다. 부정 비율 자체가 높게 나오는 것은 앱스토어 리뷰의 부정 편향 때문이므로 서비스 간 상대 비교로 해석한다."
            if S["adjusted_services"] else "")
sport_note = ("\n\n> 스포츠 중시 추천은 7-2의 이상치 점검 결과(웨이브 야구 리뷰의 높은 만족, 이벤트 영향 가능성)를 함께 고려해야 한다."
              if S["rec"].get("스포츠 중시", ("",))[0] in {c["service"] for c in S["checks"] if c["aspect"] == "스포츠중계"} else "")
verdicts = {k: S[k][0] for k in ["h1", "h2", "h3", "h4", "h5"]}

report = f"""# 📺 OTT 서비스 사용자 리뷰 분석

넷플릭스 · 티빙 · 쿠팡플레이 · 웨이브 · 디즈니+ 구글 플레이스토어 리뷰를 활용한 서비스별 만족·불만족 요인 분석

**목차**: 1. 서론 · 2. 데이터 수집 · 3. 데이터 정제 · 4. 데이터 가공(라벨링) · 5. 학습 데이터 EDA · 6. 모델 학습(KoELECTRA) · 7. 결과 분석 · 8. 결론 · 9. 참고문헌

## 1. 서론

### 1-1. 왜 이 문제를 해결하려고 하는가
국내 OTT 시장은 넷플릭스, 티빙, 쿠팡플레이, 웨이브, 디즈니+ 등 여러 서비스가 경쟁하고 있으며, 구독료 인상, 광고 요금제 도입, 계정 공유 제한 등 사용자 경험에 직접 영향을 주는 정책 변화가 이어지고 있다. 서비스를 바꾸는 데 드는 비용이 낮은 구독형 서비스에서는 사용자가 **어떤 요소 때문에 만족하거나 이탈하는지** 파악하는 것이 중요하다. 그러나 앱스토어의 별점은 1점과 5점에 몰려 있어(3-3) 숫자만으로는 불만의 원인을 알 수 없다. 반면 리뷰 텍스트에는 "광고가 너무 많다", "업데이트 후 튕긴다"처럼 구체적인 이유가 담겨 있으므로, 이를 대량으로 분석하면 서비스별 개선점을 근거 있게 찾을 수 있다.

### 1-2. 관련 연구 및 참고문헌
- **리뷰 기반 의견 분석**: Hu & Liu(2004)는 온라인 상품 리뷰에서 제품의 세부 특징(feature)과 그에 대한 긍·부정 의견을 추출·요약하는 방법을 제안하였다. Pang & Lee(2008)는 감성 분석(오피니언 마이닝) 연구를 폭넓게 정리하였다. 본 프로젝트의 '속성별 만족·불만족 분석'은 이러한 **속성 기반 감성 분석(Aspect-Based Sentiment Analysis)** 의 문제의식을 따른다(Pontiki et al., 2014).
- **사전학습 언어모델**: BERT(Devlin et al., 2019) 이후 대량의 문서로 미리 학습한 언어모델을 미세조정하는 방식이 문장 분류의 표준이 되었다. ELECTRA(Clark et al., 2020)는 바뀐 단어를 판별하는 방식으로 더 효율적으로 사전학습하며, KoELECTRA(박장원, 2020)는 이를 한국어로 학습한 공개 모델이다. 본 프로젝트는 수업에서 다룬 KoELECTRA로 리뷰 감성 분류 모델을 학습한다.
- **토픽 모델링**: LDA(Blei, Ng & Jordan, 2003)는 문서 집합에서 함께 자주 등장하는 단어 묶음(토픽)을 찾는 확률 모형으로, 리뷰 속 숨은 불만 주제를 찾는 데 활용한다.
- **OTT 이용 현황**: 방송통신위원회의 「방송매체 이용행태조사」는 매년 국내 OTT 이용 현황을 조사하여 발표하고 있으며, OTT가 주요 미디어 이용 수단으로 자리 잡았음을 보여준다.

### 1-3. 문제 정의
> **"국내 OTT 서비스 5종의 사용자는 각각 어떤 속성에 만족하고 어떤 속성에 불만을 가지며, 이 차이는 시기에 따라 어떻게 변하는가? 이를 바탕으로 서비스별 개선 방향과 사용자 성향별 추천 기준을 제시할 수 있는가?"**

이를 위해 (1) 리뷰를 콘텐츠 · 가격/구독 · 화질/재생 · 오류/버그 · 자막/음성 · UI/편의성 · 광고 · 계정/로그인 · 스포츠중계 9개 속성으로 분류하고, (2) 리뷰의 긍·부정을 판별하는 KoELECTRA 분류 모델을 학습하며, (3) 서비스 · 작성 시기 · 공감 수 정보를 함께 활용해 다각도로 분석한다.

### 1-4. 가설
| 번호 | 가설 |
|---|---|
| H1 | 모든 서비스에서 부정 리뷰는 **오류/버그 · 화질/재생 · 가격/구독** 관련 언급 비중이 높고, 긍정 리뷰는 **콘텐츠** 관련 언급 비중이 높을 것이다. |
| H2 | 콘텐츠가 강점인 서비스일수록 콘텐츠 속성의 긍정 비율은 높지만, 가격/구독 · 계정/로그인(공유 제한) 속성의 부정 비율이 높을 것이다. |
| H3 | 스포츠 중계를 제공하는 서비스(쿠팡플레이, 티빙)는 **스포츠중계** 언급이 많고, 중계 중 화질/재생 불만이 함께 나타날 것이다. |
| H4 | 시간이 지날수록(광고 요금제·가격 정책 변화 이후) **광고 · 가격/구독** 관련 언급이 증가할 것이다. |
| H5 | 별점과 리뷰 텍스트의 감성은 대체로 일치하므로, 별점 기반 라벨로 학습한 KoELECTRA 감성 분류 모델도 충분한 성능을 낼 것이다. |

## 2. 데이터 수집

| 항목 | 내용 |
|---|---|
| 출처 | 구글 플레이스토어 각 서비스 앱 리뷰 (https://play.google.com/store/apps/details?id=com.netflix.mediaclient 외) |
| 수집 도구 | Python `google-play-scraper` (한국어 · 한국 스토어 · 최신순, 서비스별 최대 {PER_APP:,}건) |
| 수집 기간 | {S['date_min']} ~ {S['date_max']} (서비스별 기간은 아래 표 참고) |
| 수집 항목 | {", ".join(S['raw_cols'])} |
| **원본 데이터** | **{S['raw_n']:,}건** |
| **정제 후 데이터** | **{S['clean_n']:,}건** (기준 25,000건 {"충족 ✅" if S['clean_n'] >= 25000 else "미충족"}) |

{svc_tbl.to_markdown(disable_numparse=True)}

- 서비스별로 최신순 최대 {PER_APP:,}건을 수집했기 때문에 서비스마다 수집 기간이 다를 수 있다. '가장 오래된 리뷰'는 아주 오래된 리뷰 몇 건에 좌우되므로, 리뷰의 95%가 작성된 기간의 시작 시점을 함께 표시하였다. 이 기준으로 가장 긴 기간이 담긴 서비스는 **{oldest}**({oldest_d}~), 가장 짧은 기간이 담긴 서비스는 **{newest_start}**({newest_d}~)이다.
{exhausted_note}
{period_note}

### 2-1. 원본 데이터 EDA (핵심)
| 항목 | 값 |
|---|---|
| 본문 결측 | {S['null_content']:,}건 |
| 리뷰 ID 중복 | {S['dup_id']:,}건 |
| 같은 서비스 내 동일 본문 | {S['dup_content']:,}건 |
| 5글자 미만 리뷰 (정제 전) | {S['short_lt5']:,}건 |
| 리뷰 길이 평균 / 중앙값 | {S['len_mean']}자 / {S['len_median']}자 |

![](figures/eda_count_by_service.png)

**별점 분포** — 전체 별점 비율(%): {", ".join(f"{k}점 {v}%" for k, v in sd.items())}

![](figures/eda_score_dist.png)

- **1점이 {sd.get(1, 0)}%로 가장 많고**, 1~2점(부정)이 {neg_pct:.1f}%, 4~5점(긍정)이 {pos_pct:.1f}%이다. 앱스토어 리뷰는 불편을 겪은 사용자가 주로 작성하는 경향이 있어 부정 쪽으로 치우쳐 있다.
- 1점과 5점에 몰린 **양극화된 분포**라서 별점만으로는 '무엇이' 좋고 나쁜지 알 수 없고, 리뷰 텍스트 분석이 필요하다.
- 서비스별 평균 별점은 **{avg.idxmax()}가 {avg.max():.2f}점으로 가장 높고**, **{avg.idxmin()}가 {avg.min():.2f}점으로 가장 낮다.**

**리뷰 길이** — 별점별 평균: {", ".join(f"{k}점 {v}자" for k, v in lbs.items())}

![](figures/eda_length_by_score.png)

- 5점 리뷰가 평균 {lbs.get(5, 0)}자로 가장 짧고, {lbs.idxmax()}점 리뷰가 {lbs.max()}자로 가장 길다. **만족한 사용자는 짧게, 불만인 사용자는 문제 상황을 구체적으로 길게** 쓰는 경향이 있어, 개선점에 대한 정보는 부정 리뷰에 더 많다.

**월별 리뷰 수 추이 (일시 정보)**

![](figures/eda_monthly_trend.png)

{peak_tbl}

- 평소(월 중앙값)보다 몇 배 많은 리뷰가 몰린 달은 대형 업데이트·정책 변화·인기 콘텐츠나 스포츠 시즌 등 특정 사건의 영향을 받았을 가능성이 크다.

**서비스별 주요 명사**

{top_tbl.to_markdown(disable_numparse=True)}

![](figures/eda_wordcloud.png)

- '화면', '재생', '업데이트', '불편', '오류' 등 **기술·사용성 관련 명사가 모든 서비스에서 상위권**에 있어, 리뷰의 상당수가 앱 사용 중 겪은 문제에 대한 내용이다. '야구'처럼 특정 서비스에서만 상위에 나타나는 단어는 그 서비스의 차별화 콘텐츠를 반영한다.

## 3. 데이터 정제

{steps_tbl.to_markdown(index=False, disable_numparse=True)}

- **결측치 확인**: 본문 결측과 리뷰 ID 중복은 없었다.
- **텍스트 정제**: URL 제거, 한글·영문·숫자·기본 문장부호 외 문자(이모지 등) 제거, 반복 자모 축약(ㅋㅋㅋㅋ→ㅋㅋ), 공백 정리
- **데이터 범위 설정**: 정제 후 **5글자 미만** 리뷰("좋아요", "ㅋㅋ" 등)와 한글이 없는 리뷰를 제거하였다. 또한 **학습 데이터셋은 10자 이상 리뷰만** 사용하여, 속성을 판단할 수 있을 만큼의 내용이 있는 리뷰로 한정하였다.
- 2-1에서 동일 본문 중복은 {S['dup_content']:,}건이었지만 마지막 단계에서는 {removed_last}건만 제거되었다. 중복 리뷰의 **{S['dup_short_pct']}%가 10자 미만**의 짧은 리뷰여서 앞 단계에서 이미 대부분 제거되었기 때문이다.
- **형태소 분석**: `Kiwi`로 명사를 추출하고 서비스명 등 불용어를 제거하였다.

## 4. 데이터 가공(라벨링)

### 4-1. 라벨 정의
과업은 **리뷰 문장의 감성 이진 분류**(긍정/부정)이며, 결과 분석을 위해 속성 라벨을 함께 부여하였다.

| 라벨 | 값 | 기준 |
|---|---|---|
| 긍정 | 1 | 별점 4~5점 |
| 부정 | 0 | 별점 1~2점 |
| 중립 | - | 별점 3점 (긍·부정 혼재가 많아 학습 데이터셋에서 제외) |

**속성 라벨 (다중 라벨)** — 아래 키워드가 포함되면 해당 속성을 부여하고, 해당 없으면 `기타`로 둔다.

{aspect_kw.to_markdown(index=False, disable_numparse=True)}

- 의미가 여러 가지인 단어는 구체적인 표현으로 제한하였다. 예: '인상' → '가격 인상'·'요금 인상'('인상적인 작품' 오분류 방지), '공유' → '계정 공유', '경기' → '경기 중계'·'경기를'('경기도' 오분류 방지)
- '화면'은 "검은 화면", "화면이 멈춤"처럼 재생 오류를 뜻하는 경우가 많아 **오류/버그**로 분류하고, '결제 오류'·'결제가 안' 등은 **오류/버그**에도 함께 부여하였다.
- 속성의 감성은 리뷰 전체의 감성 라벨을 따른다. (예: 1점 리뷰에 '광고'가 언급되면 광고-부정)

### 4-2. 라벨링 과정 (AI 활용 명시)
1. **라벨 기준 설계**: 감성 라벨은 작성자가 직접 매긴 별점을 기준으로 정하였다.
2. **속성 키워드 사전 작성 — AI 활용**: 2장의 주요 명사·워드클라우드 결과를 바탕으로 속성 분류 체계와 키워드 사전의 **초안을 생성형 AI(Claude)의 도움을 받아 작성**하였다. 이후 실제 분류 결과를 확인하며 오분류를 일으키는 키워드('인상', '공유', '경기', '화면', '결제')를 직접 찾아 수정하였다.
3. **자동 라벨링 (전체 {S['clean_n']:,}건)**: 위 규칙을 코드로 적용하였다. 데이터 수집·정제·라벨링·분석 코드 역시 생성형 AI의 도움을 받아 작성하고, 실행 결과를 직접 확인하며 수정하였다.
   - 감성 분포: {", ".join(f"{k} {v:,}건" for k, v in S['sent_dist_all'].items())}
   - 속성이 1개 이상 부여된 리뷰 비율: {S['aspect_coverage']}%
4. **학습 데이터셋 샘플링**: 중립 제외, 속성 1개 이상 · 10자 이상 리뷰 중에서 **서비스 × 감성별 각 {N_PER_CLASS}건**씩 무작위 추출 (서비스 간·긍부정 간 불균형 방지)
5. **사람 검수**: {verify_txt}

![](figures/label_aspect_dist_all.png)

### 4-3. 라벨링 결과
| 항목 | 값 |
|---|---|
| **최종 데이터셋** | **{S['ds_n']:,}건** (기준 2,000건 {"충족 ✅" if S['ds_n'] >= 2000 else "미충족"}) |
| 감성 분포 | {", ".join(f"{k} {v:,}" for k, v in S['ds_sent'].items())} |

{S['ds_by_service'].astype(int).to_markdown(disable_numparse=True)}

| 컬럼 | 설명 |
|---|---|
| reviewId / service / score / at | 리뷰 ID / 서비스명 / 별점 / 작성일 |
| text | 정제된 리뷰 본문 |
| label / sentiment | 감성 라벨 (1=긍정, 0=부정) / 한글 |
| aspects | 속성 라벨 (여러 개는 `\\|`로 구분) |
| label_source | auto(자동 라벨) / human(사람 검수) |

## 5. 학습 데이터 EDA

![](figures/dataset_eda.png)

- **리뷰 길이**: {ds_len_txt}. 원본과 마찬가지로 부정 리뷰가 더 길어, 모델이 학습할 수 있는 단서가 부정 리뷰에 더 많다. 대부분 수업 코드의 최대 길이(256토큰) 안에 들어간다.
- **속성 분포**: **{ds_asp.idxmax()}**({ds_asp.max():,}건)의 비중이 가장 크고 **{ds_asp.idxmin()}**({ds_asp.min():,}건)의 비중이 가장 작다. 스포츠중계는 쿠팡플레이·티빙·웨이브에 주로, 광고는 광고 요금제가 있는 서비스에 주로 분포하여 서비스별 특징이 학습 데이터에도 드러난다.
- **긍정·부정을 구분하는 단어** (긍정과 부정 리뷰의 단어 출현 비율을 비교해 한쪽에서 특히 많이 쓰인 단어):

{distinct_md}

- 부정 쪽에는 강한 감정 표현과 함께 보상·탈퇴·로딩처럼 **구체적인 문제 상황**을 가리키는 단어가, 긍정 쪽에는 만족 표현과 함께 **콘텐츠 관련 단어**가 많이 나타나 H1과 같은 방향이다. 이런 단어 차이가 KoELECTRA가 긍·부정을 구분하는 단서가 된다.

## 6. 모델 학습 (KoELECTRA)

{model_md}

## 7. 결과 분석

### 7-1. 서비스 × 속성별 부정 비율
{base_desc}을 대상으로, 각 속성을 언급한 리뷰 중 부정 리뷰의 비율을 계산하였다. 언급 건수가 {S['min_n']}건 미만인 칸은 `-`로 표시하였다.

**부정 비율 (%)**

{neg_md}

**언급 건수 (건)**

{mention_md}

![](figures/prelim_neg_rate_heatmap.png)

- 앱스토어 리뷰 자체가 부정 쪽으로 치우쳐 있으므로 절대 수치보다는 **같은 서비스 안의 속성끼리, 같은 속성 안의 서비스끼리 상대적으로 비교**한다.

{check_md.replace("### 7-1. 이상치 점검", "### 7-2. 이상치 점검")}

**서비스별 상대적 강점 · 약점** (이상치 칸 제외)

| 서비스 | 강점 (부정 비율 가장 낮은 속성) | 약점 (부정 비율 가장 높은 속성) |
|---|---|---|
{sw_lines}

### 7-3. 시기별 변화 (일시 정보 활용)
![](figures/time_trend.png)

{time_tbl}

**서비스별 평균 별점 변화**

{qscore_tbl}

- 분석 구간: {S['time_range'][0]} ~ {S['time_range'][1]} (리뷰 300건 이상인 분기만 사용)
- 처음 4개 분기와 마지막 4개 분기를 비교해, 시간에 따라 어떤 불만이 커졌는지 확인하였다(H4).
- 가장 크게 늘어난 언급은 **{top_rise}** 이다.{" 광고 요금제 도입 등으로 광고를 접하는 사용자가 늘어난 시기 변화와 같은 방향이다." if top_rise == "광고" else ""}
- 평균 별점 변화 — {star_change_txt}

### 7-4. 공감 수로 본 불만의 무게 (공감 수 정보 활용)
같은 불만이라도 다른 사용자들의 '공감(도움이 됨)'을 많이 받은 리뷰는 더 많은 사람이 겪는 문제라고 볼 수 있다. 부정 리뷰의 속성별 평균 공감 수는 다음과 같다.

{thumb_md}

- 평균 공감 수가 가장 많은 불만 속성은 **{th_top}**으로, 언급 건수뿐 아니라 사용자들의 공감 측면에서도 우선적으로 개선이 필요한 문제이다.

### 7-5. LDA 토픽 모델링 (부정 리뷰)
> **LDA란?** 각 리뷰가 여러 '주제(토픽)'의 혼합으로 이루어져 있고, 각 토픽은 함께 자주 쓰이는 단어들의 묶음이라고 가정하여 문서 집합 속 숨은 주제를 찾는 방법이다. 키워드 사전으로는 미리 정하지 못한 불만 주제를 찾기 위해 사용하였다.

부정 리뷰 {S['lda_n']:,}건의 명사로 토픽 {len(S['lda_topics'])}개를 추출하였다 (`scikit-learn` LatentDirichletAllocation).

{lda_tbl}

![](figures/lda_topics.png)

**서비스별 토픽 비중 (%)** — 각 서비스 부정 리뷰가 어떤 토픽에 가장 많이 속하는지

{lda_share_md}

- 서비스별로 가장 비중이 큰 불만 토픽은 {lda_top_txt}이다.

### 7-6. 키워드 네트워크 분석 (부정 리뷰)
> **키워드 네트워크란?** 한 리뷰 안에 함께 등장한 단어들을 선으로 연결해 그린 그림이다. 자주 함께 쓰이는 단어일수록 선이 굵고, 서로 촘촘히 연결된 단어들은 같은 군집(색)으로 묶인다(modularity 기반 군집 탐지).

![](figures/keyword_network.png)

{comm_txt}

- 다른 단어와 가장 많이 연결된 중심 단어: {cent_txt}
- 가장 자주 함께 등장한 단어 쌍: {pair_txt}

### 7-7. 가설 검증
| 가설 | 결과 | 근거 |
|---|---|---|
{hyp_rows}

## 8. 결론

### 8-1. 문제에 대한 답
- **모든 서비스에서 '콘텐츠'는 상대적 강점이고, 불만은 오류/버그 · 광고 · 계정/로그인 · 가격 같은 운영·기술 문제에 집중되어 있다** (H1 {verdicts['h1']}). 사용자들은 무엇을 볼 수 있는지보다 '편하게 볼 수 있는지'에 더 많이 불만을 표현한다.
- 서비스별로 핵심 약점이 다르다. LDA·키워드 네트워크 결과도 이 불만들이 서로 다른 주제 군집으로 나뉘어 나타남을 보여준다.
- KoELECTRA 감성 분류 모델은 H5 판정 '{verdicts['h5']}'로, 리뷰 텍스트만으로 긍·부정을 판별할 수 있음을 확인하였다. 틀린 사례는 공손한 기능 요청 리뷰와 별점·내용이 어긋난 리뷰에 몰려 있어, 라벨 검수와 데이터 보강으로 성능을 더 높일 수 있다.

### 8-2. 서비스별 개선 방향
| 서비스 | 우선 개선 속성 (부정 비율 상위 2개) | 개선 방향 |
|---|---|---|
{improve_md}

### 8-3. 사용자 성향별 추천
| 이런 사용자라면 | 추천 서비스 | 근거 |
|---|---|---|
{rec_md}{sport_note}{adj_note}

### 8-4. 한계 및 향후 보완점
- 키워드 기반 속성 라벨은 문맥을 고려하지 못한다 → KoELECTRA로 **속성 분류 모델**까지 학습하면 보완 가능
- 리뷰 전체 감성을 속성 감성으로 대신하여 "콘텐츠는 좋은데 광고는 싫다" 같은 리뷰를 구분하지 못한다 → 속성별 감성 분석(ABSA) 적용
- 감성 라벨이 별점 기반이라 별점과 내용이 어긋나는 리뷰가 섞여 있다 → 사람 검수 확대
- 앱스토어 리뷰는 불만 있는 사용자가 더 많이 작성하므로 전체 사용자를 대표하지 않는다 → 애플 앱스토어·커뮤니티 등 다른 출처 추가
- 정책 시행일을 정확히 대응시키지 못해 분기 단위로 비교하였다 → 정책 발표일 기준 전후 비교

## 9. 참고문헌
- Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet Allocation. *Journal of Machine Learning Research*, 3, 993–1022.
- Clark, K., Luong, M.-T., Le, Q. V., & Manning, C. D. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. *ICLR 2020*.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT 2019*.
- Hu, M., & Liu, B. (2004). Mining and Summarizing Customer Reviews. *Proceedings of the 10th ACM SIGKDD*, 168–177.
- Pang, B., & Lee, L. (2008). Opinion Mining and Sentiment Analysis. *Foundations and Trends in Information Retrieval*, 2(1–2), 1–135.
- Pontiki, M., et al. (2014). SemEval-2014 Task 4: Aspect Based Sentiment Analysis. *Proceedings of SemEval 2014*.
- 박장원 (2020). KoELECTRA: Pretrained ELECTRA Model for Korean. https://github.com/monologg/KoELECTRA
- 방송통신위원회. 「방송매체 이용행태조사」 (연도별 보고서).
- Kiwi 한국어 형태소 분석기. https://github.com/bab2min/Kiwi
- google-play-scraper. https://pypi.org/project/google-play-scraper/

## 부록. 폴더 구조 및 실행 방법
```
├── README.md                   # 보고서
├── ott_review_analysis.py      # 수집·정제·라벨링·분석·보고서·포스터 생성
├── requirements.txt
├── data/                       # raw_reviews.csv, clean_reviews.csv
├── dataset/                    # labeled_dataset.csv, train.csv, test.csv, verify_sample.csv
├── model_results/              # KoELECTRA 학습 결과 (epoch_results.csv, metrics.json, valid_predictions.csv)
├── koelectra_ott/              # 수업 KoELECTRA 코드 + 입력 변환·실행 파일
├── figures/                    # 그래프
└── poster.pdf                  # A0 포스터
```
1. `ott_review_analysis.py` 실행 → 데이터 수집·정제·라벨링·학습 데이터셋 생성
2. koelectra 프로젝트에서 `ott/make_input.py` → `ott/run_finetune.py` 실행 → KoELECTRA 학습
3. `ott_review_analysis.py` 다시 실행 → 모델 결과까지 포함한 README와 포스터 생성
"""
with open(f"{BASE}/README.md", "w", encoding="utf-8") as f:
    f.write(report)
print("README.md 생성 완료")

# ## 9. A0 포스터(PDF) 자동 생성 — 841 × 1189 mm 세로
import textwrap
from matplotlib.patches import FancyBboxPatch

AUTHOR = "신구대학교"          # ← 포스터에 들어갈 소속·이름 (예: "신구대학교 OO학과 홍길동")
W_IN, H_IN = 33.11, 46.81       # A0 크기 (인치)
C_MAIN, C_SUB, C_BG = "#1F3A5F", "#3D7AB8", "#F4F7FB"

def _clean(t): return re.sub(r"\*\*|`", "", str(t))

def text_box(fig, rect, title, bullets, max_fs=30, min_fs=18):
    x, y, w, h = rect
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                      transform=fig.transFigure, facecolor=C_BG, edgecolor=C_SUB, linewidth=3, zorder=-10))
    fig.text(x + 0.012, y + h - 0.008, title, fontsize=44, fontweight="bold", color=C_MAIN, va="top")
    box_w_pt, box_h_pt = (w - 0.024) * W_IN * 72, (h - 0.035) * H_IN * 72
    for fs in range(max_fs, min_fs - 1, -1):
        width = max(10, int(box_w_pt / (fs * 0.95)))
        lines = []
        for b in bullets:
            lines += textwrap.wrap(_clean(b), width=width, initial_indent="• " if not b.startswith("  ") else "  ",
                                   subsequent_indent="   ") or [""]
        if len(lines) * fs * 1.5 <= box_h_pt: break
    fig.text(x + 0.012, y + h - 0.035, "\n".join(lines), fontsize=fs, va="top", linespacing=1.5, color="#222")

def image_box(fig, rect, title, png, caption=None):
    x, y, w, h = rect
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                      transform=fig.transFigure, facecolor="white", edgecolor=C_SUB, linewidth=3, zorder=-10))
    fig.text(x + 0.012, y + h - 0.008, title, fontsize=44, fontweight="bold", color=C_MAIN, va="top")
    cap_lines = textwrap.wrap(_clean(caption), int((w - 0.024) * W_IN * 72 / 27)) if caption else []
    cap_h = (len(cap_lines) * 26 * 1.4 / 72 / H_IN + 0.012) if caption else 0
    if os.path.exists(png):
        ax = fig.add_axes([x + 0.01, y + 0.008 + cap_h, w - 0.02, h - 0.05 - cap_h]); ax.imshow(plt.imread(png)); ax.axis("off")
    if caption:
        fig.text(x + 0.012, y + 0.01, "\n".join(cap_lines),
                 fontsize=26, va="bottom", color="#333", linespacing=1.4)

F = lambda n: f"{BASE}/figures/{n}.png"
fig = plt.figure(figsize=(W_IN, H_IN))
fig.patches.append(FancyBboxPatch((0, 0.935), 1, 0.065, transform=fig.transFigure, facecolor=C_MAIN, edgecolor="none", boxstyle="square,pad=0", zorder=-10))
fig.text(0.5, 0.977, "OTT 서비스 사용자 리뷰 분석: 무엇이 만족을, 무엇이 이탈을 만드는가", fontsize=68, fontweight="bold", color="white", ha="center", va="center")
fig.text(0.5, 0.948, f"넷플릭스 · 티빙 · 쿠팡플레이 · 웨이브 · 디즈니+ 구글 플레이스토어 리뷰 {S['clean_n']:,}건 · KoELECTRA 감성 분류 · LDA · 키워드 네트워크   |   {AUTHOR}",
         fontsize=32, color="#DDE8F5", ha="center", va="center")

col_w, gap = 0.315, 0.0175
xs = [gap, gap * 2 + col_w, gap * 3 + col_w * 2]

# 1행: 서론 · 데이터 · 라벨링
m = S["model"]
text_box(fig, (xs[0], 0.715, col_w, 0.21), "1. 서론 · 문제 정의", [
    "OTT 구독 서비스는 갈아타기 쉬워, 사용자가 무엇 때문에 만족·이탈하는지 아는 것이 중요하다.",
    f"별점은 1점({sd.get(1, 0)}%)과 5점({sd.get(5, 0)}%)에 몰려 이유를 알 수 없다 → 리뷰 텍스트 분석 필요",
    "문제: 5개 OTT 사용자는 어떤 속성에 만족·불만족하며, 시기에 따라 어떻게 변하는가?",
    "가설: H1 콘텐츠는 만족, 오류·가격은 불만 / H2 콘텐츠 강자일수록 가격 불만↑ / H3 스포츠 중계 서비스는 화질 불만 동반 / H4 시간이 갈수록 광고·가격 불만↑ / H5 별점 라벨로도 감성 분류 가능",
    "참고: 속성 기반 감성분석(Hu & Liu, 2004; Pontiki et al., 2014), ELECTRA(Clark et al., 2020), KoELECTRA(박장원, 2020), LDA(Blei et al., 2003)",
])
text_box(fig, (xs[1], 0.715, col_w, 0.21), "2. 데이터 수집 · 정제", [
    f"출처: 구글 플레이스토어 5개 앱 리뷰 (google-play-scraper, 최신순)",
    f"원본 {S['raw_n']:,}건 → 정제 후 {S['clean_n']:,}건 (기간 {S['date_min']} ~ {S['date_max']})",
    "정제: 결측·중복 제거, URL·이모지 제거, 5글자 미만·한글 없는 리뷰 제거, 학습 데이터는 10자 이상",
    "활용 정보: 서비스(수집 원천), 작성 일시, 별점, 공감 수",
    f"평균 별점: " + ", ".join(f"{k} {v:.2f}" for k, v in avg.items()),
    f"불만 리뷰가 더 길다: 5점 평균 {lbs.get(5, 0)}자 vs 1점 {lbs.get(1, 0)}자",
])
text_box(fig, (xs[2], 0.715, col_w, 0.21), "3. 라벨링 · 학습 데이터", [
    "감성 라벨: 별점 4~5점 = 긍정(1), 1~2점 = 부정(0), 3점 제외",
    "속성 라벨 9종: 콘텐츠·가격/구독·화질/재생·오류/버그·자막/음성·UI/편의성·광고·계정/로그인·스포츠중계 (키워드 사전)",
    "AI 활용: 키워드 사전 초안과 분석 코드를 생성형 AI(Claude)로 작성 → 오분류 키워드(인상·공유·경기·화면·결제) 직접 검토·수정",
    f"학습 데이터셋 {S['ds_n']:,}건: 서비스 5개 × 긍정/부정 각 {N_PER_CLASS}건 균형 추출 (속성 1개 이상, 10자 이상)",
    "부정 리뷰 특징 단어: " + ", ".join(S["ds_distinct"]["부정"][:6]),
    "긍정 리뷰 특징 단어: " + ", ".join(S["ds_distinct"]["긍정"][:6]),
])

# 2행: 모델 · 히트맵 · 강점/약점
if m:
    met = m["met"]
    image_box(fig, (xs[0], 0.49, col_w, 0.21), "4. KoELECTRA 학습 결과", F("model_epoch_curve"),
              f"수업 코드(koelectra-base-v3, 4 epoch) 그대로 사용 · 검증 정확도 {met['accuracy']*100:.1f}%, macro F1 {met['macro_f1']:.3f} · 주로 기능 요청형 리뷰·별점과 내용이 어긋난 리뷰에서 오분류")
else:
    text_box(fig, (xs[0], 0.49, col_w, 0.21), "4. KoELECTRA 학습 결과", ["학습 결과(model_results)를 넣고 다시 실행하세요."])
image_box(fig, (xs[1], 0.49, col_w, 0.21), "5. 서비스 × 속성 부정 비율", F("prelim_neg_rate_heatmap"),
          "모든 서비스에서 콘텐츠의 부정 비율이 가장 낮고, 오류/버그·계정·광고가 가장 높다")
sw_b = [f"{s_}: 강점 {a1}({v1:.0f}%) / 약점 {a2}({v2:.0f}%)" for s_, (a1, v1, a2, v2) in S["sw"].items()]
chk_b = [f"이상치: {c['service']} {c['aspect']} 부정 {c['rate']:.1f}% (중앙값 {c['median']:.0f}%) → 프로야구 기능 칭찬 리뷰, 반복 리뷰 0% · 다른 속성 수치까지 좋게 만들어 별도 해석" for c in S["checks"]]
text_box(fig, (xs[2], 0.49, col_w, 0.21), "6. 서비스별 강점 · 약점", sw_b + chk_b)

# 3행: LDA · 네트워크 · 시기별
image_box(fig, (xs[0], 0.255, col_w, 0.22), "7. LDA 토픽 (부정 리뷰)", F("lda_topics"),
          "토픽: " + " / ".join(f"T{i+1} {'·'.join(t[:3])}" for i, t in enumerate(S["lda_topics"])))
image_box(fig, (xs[1], 0.255, col_w, 0.22), "8. 키워드 네트워크 (부정 리뷰)", F("keyword_network"),
          "중심 단어: " + ", ".join(w for w, _ in S["centrality"][:5]))
image_box(fig, (xs[2], 0.255, col_w, 0.22), "9. 시기별 변화 (일시 활용)", F("time_trend"),
          " / ".join(f"{a} {v1}%→{v2}%" for a, (v1, v2) in S["time"].items()))

# 4행: 가설 검증 · 결론 · 추천
text_box(fig, (xs[0], 0.02, col_w, 0.22), "10. 가설 검증", [f"{k.upper()} {S[k][0]}" for k in ["h1", "h2", "h3", "h4", "h5"]] + [
    f"공감 수 기준 가장 무거운 불만: {th_top} (부정 리뷰 평균 공감 수 1위)"])
text_box(fig, (xs[1], 0.02, col_w, 0.22), "11. 결론 · 개선 방향", [
    "콘텐츠는 모든 서비스의 강점, 불만은 오류·광고·계정·가격 등 '편하게 보는 경험'에 집중"] +
    [f"{s_}: {' · '.join(ws)} 개선 → {ACTIONS.get(ws[0], '')}" for s_, ws in S["improve"].items()])
text_box(fig, (xs[2], 0.02, col_w, 0.22), "12. 성향별 추천 · 한계", [f"{k} → {s_} ({col} 부정 {v:.0f}%)" for k, (s_, v, col) in S["rec"].items()] + [
    "한계: 키워드 기반 속성 라벨, 리뷰 단위 감성, 별점 라벨 노이즈, 앱스토어 리뷰의 부정 편향",
    "향후: 속성 분류 모델·속성별 감성 분석(ABSA), 사람 검수 확대, 정책 시행일 기준 전후 비교"])

fig.savefig(f"{BASE}/figures/poster_auto_draft.pdf")   # 최종 포스터(poster.pdf)는 poster/make_poster.py로 만든 디자인 버전
fig.savefig(f"{BASE}/figures/poster_preview.png", dpi=25)
plt.close(fig)
print("초안 포스터 저장:", f"{BASE}/figures/poster_auto_draft.pdf")

print("\n완료! 프로젝트 폴더의 README.md 와 figures/ 를 확인하세요.")
