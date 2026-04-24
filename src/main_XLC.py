"""
난임 시술 임신 성공 여부 예측 — v6
================================================
수정 사항 (v5 → v6):
  [버그 수정]
  ① 컬럼명 오타 수정 (미세주사→미세주입, 착상 전 유전자→착상 전 유전 등)
  ② DROP_COLS에 없는 컬럼명 수정 (냉동 배아 경과일 → 난자 해동 경과일)
  ③ 배아 생성 주요 이유 검색어 수정 ('현재 시술 용' → '현재 시술용')
  ④ 배란 유도 유형 매핑 수정 (실제 값 기준)
  ⑤ 정자 출처 매핑에 '미할당' 추가

  [Data Leakage 방지]
  ⑥ Bayesian Target Encoding: train은 OOF 방식, test는 train 전체 통계 사용 → ✅ 유지
  ⑦ 모든 인코딩 train 기준으로만 생성 → ✅ 유지
  ⑧ 결측치: train 중앙값 저장 → test 적용 → ✅ 유지

실행 방법:
    (프로젝트 루트에서) python src/main_v6.py
    또는
    (src/ 폴더 안에서)  python main_v6.py

폴더 구조:
    project/                           ← 프로젝트 루트 (여기서 실행 권장)
    ├── data/
    │   ├── train.csv
    │   ├── test.csv
    │   └── sample_submission.csv
    ├── src/
    │   └── main_v6.py                 ← 이 파일
    ├── models/                        ← 피처 중요도 등 모델 산출물 (자동 생성)
    ├── submission/                    ← 제출용 CSV (자동 생성)
    └── logs/                          ← 실행 로그 (자동 생성)
"""

import sys, io, os, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
import optuna
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

# 이 파일은 src/ 폴더에 위치 → 프로젝트 루트는 한 단계 위
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

os.makedirs(os.path.join(ROOT, 'models'),     exist_ok=True)
os.makedirs(os.path.join(ROOT, 'logs'),       exist_ok=True)
os.makedirs(os.path.join(ROOT, 'submission'), exist_ok=True)

plt.rcParams['font.family'] = 'Malgun Gothic'   # Windows
# plt.rcParams['font.family'] = 'AppleGothic'   # macOS
plt.rcParams['axes.unicode_minus'] = False

TARGET  = '임신 성공 여부'
ID_COL  = 'ID'
N_FOLDS = 5

log_lines = []
def log(msg=''):
    print(msg, flush=True)
    log_lines.append(str(msg))

def save_log():
    with open(os.path.join(ROOT, 'logs', 'v6_run.log'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines))

# ════════════════════════════════════════════════════════════════
# 1. 데이터 로드
# ════════════════════════════════════════════════════════════════
log("=" * 60)
log("1. 데이터 로드")
log("=" * 60)

train      = pd.read_csv(os.path.join(ROOT, 'data', 'train.csv'))
test       = pd.read_csv(os.path.join(ROOT, 'data', 'test.csv'))
sample_sub = pd.read_csv(os.path.join(ROOT, 'data', 'sample_submission.csv'))

log(f"  Train : {train.shape}")
log(f"  Test  : {test.shape}")
log(f"  타겟 - 성공: {train[TARGET].mean()*100:.1f}% / 실패: {(1-train[TARGET].mean())*100:.1f}%")

# ════════════════════════════════════════════════════════════════
# 2. 전처리  (Data Leakage 방지 — 수정하지 마세요)
# ════════════════════════════════════════════════════════════════
log("\n" + "=" * 60)
log("2. 전처리")
log("=" * 60)

# ── 2-1. 제거 컬럼 ───────────────────────────────────────────────
DROP_COLS = [
    '난자 해동 경과일',                        # 결측 99.4%
    '배아 해동 경과일',                        # 결측 84.3%
    '임신 시도 또는 마지막 임신 경과 연수',     # 결측 96.3%
    '불임 원인 - 여성 요인',                   # 분산 ≈ 0 (값=0건)
    '불임 원인 - 자궁경부 문제',               # 분산 ≈ 0 (10건)
    '불임 원인 - 정자 농도',                   # 분산 ≈ 0 (276건)
    '불임 원인 - 정자 면역학적 요인',           # 분산 ≈ 0 (1건)
    '불임 원인 - 정자 운동성',                 # 분산 ≈ 0 (97건)
    '불임 원인 - 정자 형태',                   # 분산 ≈ 0 (143건)
]
drop_cols = [c for c in DROP_COLS if c in train.columns]
train.drop(columns=drop_cols, inplace=True)
test.drop(columns=[c for c in drop_cols if c in test.columns], inplace=True)
log(f"  제거 컬럼: {len(drop_cols)}개")

# ── 2-2. IVF / DI 분리 ───────────────────────────────────────────
ivf_train = train[train['시술 유형'] == 'IVF'].copy().reset_index(drop=True)
di_train  = train[train['시술 유형'] == 'DI'].copy().reset_index(drop=True)
ivf_test  = test[test['시술 유형'] == 'IVF'].copy().reset_index(drop=True)
di_test   = test[test['시술 유형'] == 'DI'].copy().reset_index(drop=True)
log(f"  IVF — Train: {len(ivf_train):,}건 / Test: {len(ivf_test):,}건")
log(f"  DI  — Train: {len(di_train):,}건  / Test: {len(di_test):,}건")

# ── 2-3. 결측치 처리 ─────────────────────────────────────────────
# ✅ train 중앙값 계산 → test에 적용 (Leakage 방지)
def handle_missing(df, train_medians=None, is_train=True, is_ivf=True):
    df = df.copy()

    # PGS/PGD: 결측 = 미시행 = 0
    for col in ['PGS 시술 여부', 'PGD 시술 여부',
                '착상 전 유전 검사 사용 여부', '착상 전 유전 진단 사용 여부']:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # DI 배아 관련: 구조적 결측 = 0
    if not is_ivf:
        embryo_cols = [
            '총 생성 배아 수', '미세주입된 난자 수', '미세주입에서 생성된 배아 수',
            '이식된 배아 수', '미세주입 배아 이식 수', '저장된 배아 수',
            '미세주입 후 저장된 배아 수', '해동된 배아 수', '해동 난자 수',
            '수집된 신선 난자 수', '저장된 신선 난자 수', '혼합된 난자 수',
            '파트너 정자와 혼합된 난자 수', '기증자 정자와 혼합된 난자 수',
            '동결 배아 사용 여부', '신선 배아 사용 여부', '기증 배아 사용 여부',
            '난자 채취 경과일', '난자 혼합 경과일', '배아 이식 경과일',
        ]
        for col in embryo_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0)

    # IVF 경과일: -1 = 동결 배아 사용 신호
    if is_ivf:
        for col in ['난자 채취 경과일', '난자 혼합 경과일', '배아 이식 경과일']:
            if col in df.columns:
                df[col] = df[col].fillna(-1)

    # 나머지 수치형: train 중앙값 계산 또는 적용
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude  = [TARGET, ID_COL] if is_train else [ID_COL]
    num_cols = [c for c in num_cols if c not in exclude and df[c].isnull().sum() > 0]

    if is_train:
        medians = {}
        for col in num_cols:
            fill_val     = df[col].median() if is_ivf else 0
            medians[col] = fill_val
            df[col]      = df[col].fillna(fill_val)
        return df, medians
    else:
        for col in num_cols:
            df[col] = df[col].fillna(train_medians.get(col, 0))
        return df, None

ivf_train, ivf_medians = handle_missing(ivf_train, is_train=True,  is_ivf=True)
di_train,  di_medians  = handle_missing(di_train,  is_train=True,  is_ivf=False)
ivf_test,  _           = handle_missing(ivf_test,  train_medians=ivf_medians, is_train=False, is_ivf=True)
di_test,   _           = handle_missing(di_test,   train_medians=di_medians,  is_train=False, is_ivf=False)

# ── 2-4. 순서형 인코딩 ───────────────────────────────────────────
age_map   = {'만18-34세':0,'만35-37세':1,'만38-39세':2,'만40-42세':3,
             '만43-44세':4,'만45-50세':5,'알 수 없음':-1}
count_map = {'0회':0,'1회':1,'2회':2,'3회':3,'4회':4,'5회':5,'6회 이상':6}
donor_map = {'만20세 이하':0,'만21-25세':1,'만26-30세':2,'만31-35세':3,
             '만36-40세':4,'만41-45세':5,'알 수 없음':-1}
ORDINAL = {
    '시술 당시 나이': age_map,
    '총 시술 횟수': count_map, '클리닉 내 총 시술 횟수': count_map,
    'IVF 시술 횟수': count_map, 'DI 시술 횟수': count_map,
    '총 임신 횟수': count_map, 'IVF 임신 횟수': count_map, 'DI 임신 횟수': count_map,
    '총 출산 횟수': count_map, 'IVF 출산 횟수': count_map, 'DI 출산 횟수': count_map,
    '난자 기증자 나이': donor_map, '정자 기증자 나이': donor_map,
}

def encode_ordinal(df):
    df = df.copy()
    for col, mapping in ORDINAL.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(-1).astype(int)
    return df

# ── 2-5. 명목형 인코딩 ───────────────────────────────────────────
# ✅ 모든 매핑을 train 기준으로만 생성 (Leakage 방지)
def encode_nominal(train_df, test_df):
    train_df, test_df = train_df.copy(), test_df.copy()

    # 시술 시기 코드 — train 기준 Label Encoding
    if '시술 시기 코드' in train_df.columns:
        m = {v: i for i, v in enumerate(sorted(train_df['시술 시기 코드'].dropna().unique()))}
        train_df['시술 시기 코드'] = train_df['시술 시기 코드'].map(m).fillna(-1).astype(int)
        test_df['시술 시기 코드']  = test_df['시술 시기 코드'].map(m).fillna(-1).astype(int)

    # 배란 유도 유형 — 실제 데이터 값 기준 매핑
    if '배란 유도 유형' in train_df.columns:
        m = {'생식선 자극 호르몬': 0, '세트로타이드 (억제제)': 1,
             '기록되지 않은 시행': 2, '알 수 없음': -1}
        train_df['배란 유도 유형'] = train_df['배란 유도 유형'].map(m).fillna(-1).astype(int)
        test_df['배란 유도 유형']  = test_df['배란 유도 유형'].map(m).fillna(-1).astype(int)

    if '난자 출처' in train_df.columns:
        m = {'본인 제공': 0, '기증 제공': 1, '알 수 없음': -1}
        train_df['난자 출처'] = train_df['난자 출처'].map(m).fillna(-1).astype(int)
        test_df['난자 출처']  = test_df['난자 출처'].map(m).fillna(-1).astype(int)

    # 정자 출처 — '미할당' 포함
    if '정자 출처' in train_df.columns:
        m = {'배우자 제공': 0, '기증 제공': 1, '배우자 및 기증 제공': 2, '미할당': -1}
        train_df['정자 출처'] = train_df['정자 출처'].map(m).fillna(-1).astype(int)
        test_df['정자 출처']  = test_df['정자 출처'].map(m).fillna(-1).astype(int)

    # 특정 시술 유형 → 키워드 이진 추출 (행 내부 연산 — Leakage 아님)
    if '특정 시술 유형' in train_df.columns:
        for df in [train_df, test_df]:
            s = df['특정 시술 유형'].fillna('')
            df['시술_BLASTOCYST'] = s.str.contains('BLASTOCYST').astype(int)
            df['시술_ICSI']       = s.str.contains('ICSI').astype(int)
            df['시술_AH']         = s.str.contains('AH').astype(int)
            df['시술_REPEAT']     = s.str.contains(':').astype(int)
            df['시술_IUI']        = s.str.contains('IUI').astype(int)
        train_df.drop(columns=['특정 시술 유형'], inplace=True)
        test_df.drop(columns=['특정 시술 유형'], inplace=True)

    # 배아 생성 주요 이유 — 실제 데이터 값 기준 키워드 추출
    if '배아 생성 주요 이유' in train_df.columns:
        for df in [train_df, test_df]:
            df['배아_현재시술용'] = df['배아 생성 주요 이유'].fillna('').str.contains('현재 시술용').astype(int)
            df['배아_저장용']    = df['배아 생성 주요 이유'].fillna('').str.contains('배아 저장용').astype(int)
        train_df.drop(columns=['배아 생성 주요 이유'], inplace=True)
        test_df.drop(columns=['배아 생성 주요 이유'], inplace=True)

    # 시술 유형 → 이진 (IVF=1, DI=0)
    if '시술 유형' in train_df.columns:
        train_df['시술 유형'] = (train_df['시술 유형'] == 'IVF').astype(int)
        test_df['시술 유형']  = (test_df['시술 유형'] == 'IVF').astype(int)

    # 잔여 object 컬럼 제거
    for df in [train_df, test_df]:
        obj = [c for c in df.select_dtypes('object').columns if c not in [ID_COL, TARGET]]
        if obj:
            df.drop(columns=obj, inplace=True)

    return train_df, test_df

ivf_train = encode_ordinal(ivf_train); ivf_test  = encode_ordinal(ivf_test)
di_train  = encode_ordinal(di_train);  di_test   = encode_ordinal(di_test)
ivf_train, ivf_test = encode_nominal(ivf_train, ivf_test)
di_train,  di_test  = encode_nominal(di_train,  di_test)

# ── 2-6. Bayesian Smoothed Target Encoding (시술 시기 코드) ──────
# ✅ Leakage 없음: train은 OOF 방식, test는 train 전체 통계 사용
def bayesian_target_encode(train_df, test_df, col, smoothing=200):
    if col not in train_df.columns:
        return train_df, test_df
    global_mean = train_df[TARGET].mean()   # train TARGET만 사용
    te_col      = col + '_te'
    train_df    = train_df.copy()
    train_df[te_col] = global_mean

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, val_idx in skf.split(train_df, train_df[TARGET]):
        fold_df  = train_df.iloc[tr_idx]   # fold 밖 TARGET 미사용
        stats    = fold_df.groupby(col)[TARGET].agg(['sum', 'count'])
        stats['sm'] = (stats['sum'] + global_mean * smoothing) / (stats['count'] + smoothing)
        train_df.loc[train_df.index[val_idx], te_col] = (
            train_df.iloc[val_idx][col].map(stats['sm']).fillna(global_mean)
        )

    # test: train 전체 통계 사용 (test 통계 사용 금지)
    test_df  = test_df.copy()
    all_s    = train_df.groupby(col)[TARGET].agg(['sum', 'count'])
    all_s['sm'] = (all_s['sum'] + global_mean * smoothing) / (all_s['count'] + smoothing)
    test_df[te_col] = test_df[col].map(all_s['sm']).fillna(global_mean)
    return train_df, test_df

ivf_train, ivf_test = bayesian_target_encode(ivf_train, ivf_test, '시술 시기 코드')
di_train,  di_test  = bayesian_target_encode(di_train,  di_test,  '시술 시기 코드')
# 참고: 클리닉별 성공률 범위가 2.4%p로 매우 좁아 TE 효과가 제한적.
# 그러나 다른 피처와의 교호작용 피처를 위해 유지.
log("  Bayesian Target Encoding 완료")

# 컬럼 일치 검증
for name, tr, te in [('IVF', ivf_train, ivf_test), ('DI', di_train, di_test)]:
    tr_c = set(c for c in tr.columns if c not in [TARGET, ID_COL])
    te_c = set(c for c in te.columns if c not in [ID_COL])
    diff = tr_c.symmetric_difference(te_c)
    log(f"  [{name}] Train {len(tr_c)}개 / Test {len(te_c)}개  {'✅ 일치' if not diff else f'⚠ 불일치:{diff}'}")

# ════════════════════════════════════════════════════════════════
# 3. 피처 엔지니어링  (행 내부 연산만 — Leakage 없음)
# ════════════════════════════════════════════════════════════════
log("\n" + "=" * 60)
log("★ 3. 피처 엔지니어링")
log("=" * 60)

# 나이 구간 중간값 (도메인 지식 기반 상수)
AGE_MID = {0: 26.0, 1: 36.0, 2: 38.5, 3: 41.0, 4: 43.5, 5: 47.5, -1: 38.5}

def map_embryo_score(x):
    """배아 수별 임신 성공률 (EDA 기반 비선형 점수)"""
    if pd.isna(x) or x < 0: return 0.17
    x = int(x)
    table = {0: 0.17, 1: 0.14, 2: 0.14}
    if x in table: return table[x]
    if x <= 4:  return 0.26
    if x <= 6:  return 0.31
    if x <= 9:  return 0.35
    if x <= 14: return 0.36
    return 0.31

def map_egg_score(x):
    """난자 수별 임신 성공률 (EDA 기반 비선형 점수)"""
    if pd.isna(x) or x < 0: return 0.24
    x = int(x)
    if x == 0:  return 0.24
    if x <= 3:  return 0.10
    if x <= 6:  return 0.21
    if x <= 9:  return 0.27
    if x <= 12: return 0.32
    if x <= 17: return 0.34
    return 0.30

def add_features(df, is_ivf=True):
    """
    파생 피처 추가
    ✅ 모든 연산은 행(row) 내부에서만 수행 — Leakage 없음
    """
    df = df.copy()

    # ── 나이 연속형 변환 ──────────────────────────────────────────
    if '시술 당시 나이' in df.columns:
        df['나이_연속값']      = df['시술 당시 나이'].map(AGE_MID).fillna(38.5)
        df['나이_연속값_제곱'] = df['나이_연속값'] ** 2
        df['나이_35이상']     = (df['시술 당시 나이'] >= 1).astype(int)
        df['나이_40이상']     = (df['시술 당시 나이'] >= 3).astype(int)
        df['나이_43이상']     = (df['시술 당시 나이'] >= 4).astype(int)

    # ── 공통 이력 피처 ────────────────────────────────────────────
    if '총 시술 횟수' in df.columns and '총 임신 횟수' in df.columns:
        d = df['총 시술 횟수'].replace(6, 7).clip(lower=1)
        df['누적_임신성공률'] = (df['총 임신 횟수'].replace(6, 7) / d).clip(0, 1)

    if '총 임신 횟수' in df.columns and '총 출산 횟수' in df.columns:
        d = df['총 임신 횟수'].replace(6, 7).clip(lower=1)
        df['누적_출산성공률'] = (df['총 출산 횟수'].replace(6, 7) / d).clip(0, 1)

    if '클리닉 내 총 시술 횟수' in df.columns and '총 시술 횟수' in df.columns:
        d = df['총 시술 횟수'].replace(6, 7).clip(lower=1)
        df['클리닉_충성도'] = (df['클리닉 내 총 시술 횟수'].replace(6, 7) / d).clip(0, 1)

    if '총 임신 횟수' in df.columns:
        df['임신경험_없음'] = (df['총 임신 횟수'] == 0).astype(int)
    if '총 출산 횟수' in df.columns:
        df['출산경험_여부'] = (df['총 출산 횟수'] > 0).astype(int)
    if '총 시술 횟수' in df.columns:
        df['초시술_여부'] = (df['총 시술 횟수'] == 0).astype(int)

    # 불임 원인 복합도
    cause_cols = [c for c in df.columns if '불임 원인' in c and c not in DROP_COLS]
    if cause_cols:
        df['불임원인_복합도'] = df[cause_cols].sum(axis=1)

    # ── IVF 전용 피처 ────────────────────────────────────────────
    if is_ivf:
        # 배아/난자 비율 피처
        if '총 생성 배아 수' in df.columns and '혼합된 난자 수' in df.columns:
            df['수정률'] = (df['총 생성 배아 수'] / df['혼합된 난자 수'].clip(lower=1)).clip(0, 1)

        if '미세주입에서 생성된 배아 수' in df.columns and '미세주입된 난자 수' in df.columns:
            df['ICSI_수정률'] = (df['미세주입에서 생성된 배아 수'] / df['미세주입된 난자 수'].clip(lower=1)).clip(0, 1)

        if '이식된 배아 수' in df.columns and '총 생성 배아 수' in df.columns:
            df['이식률'] = (df['이식된 배아 수'] / df['총 생성 배아 수'].clip(lower=1)).clip(0, 1)

        if '저장된 배아 수' in df.columns and '총 생성 배아 수' in df.columns:
            df['저장률'] = (df['저장된 배아 수'] / df['총 생성 배아 수'].clip(lower=1)).clip(0, 1)

        if all(c in df.columns for c in ['총 생성 배아 수', '이식된 배아 수', '저장된 배아 수']):
            d = df['총 생성 배아 수'].clip(lower=1)
            df['배아_총활용률'] = ((df['이식된 배아 수'] + df['저장된 배아 수']) / d).clip(0, 1)

        if '미세주입된 난자 수' in df.columns and '수집된 신선 난자 수' in df.columns:
            df['난자_성숙률'] = (df['미세주입된 난자 수'] / df['수집된 신선 난자 수'].clip(lower=1)).clip(0, 1)

        # 총 유용 배아 수
        if '이식된 배아 수' in df.columns and '저장된 배아 수' in df.columns:
            df['총_유용배아수']     = df['이식된 배아 수'] + df['저장된 배아 수']
            df['총_유용배아수_log'] = np.log1p(df['총_유용배아수'])

        # 로그 변환 (카운트 피처 안정화)
        for col in ['총 생성 배아 수', '수집된 신선 난자 수', '혼합된 난자 수', '미세주입된 난자 수']:
            if col in df.columns:
                df[col + '_log'] = np.log1p(df[col].clip(lower=0))

        # 이식 경과일 피처 (EDA: 5일차가 40.4%로 최고 성공률)
        if '배아 이식 경과일' in df.columns:
            df['이식일_최적구간'] = df['배아 이식 경과일'].isin([4, 5]).astype(int)
            df['이식일_3일']     = (df['배아 이식 경과일'] == 3).astype(int)
            df['이식일_결측']    = (df['배아 이식 경과일'] == -1).astype(int)
            df['배반포_추정']    = (df['배아 이식 경과일'] == 5).astype(int)

        if '동결 배아 사용 여부' in df.columns:
            df['FER_시술'] = df['동결 배아 사용 여부'].astype(int)

        # 비선형 점수 (EDA 기반)
        if '총 생성 배아 수' in df.columns:
            df['배아수_성공률점수'] = df['총 생성 배아 수'].apply(map_embryo_score)
        if '수집된 신선 난자 수' in df.columns:
            df['난자수_성공률점수'] = df['수집된 신선 난자 수'].apply(map_egg_score)

        # 이식 배아 수 구간
        if '이식된 배아 수' in df.columns:
            df['이식배아_최적']  = df['이식된 배아 수'].isin([1, 2]).astype(int)
            df['이식배아_0개']   = (df['이식된 배아 수'] == 0).astype(int)
            df['이식배아_3이상'] = (df['이식된 배아 수'] >= 3).astype(int)

        # IVF 이전 실패 이력
        if 'IVF 시술 횟수' in df.columns and 'IVF 임신 횟수' in df.columns:
            att = df['IVF 시술 횟수'].replace(6, 7).clip(0)
            suc = df['IVF 임신 횟수'].replace(6, 7).clip(0)
            df['IVF_이전실패수']  = (att - suc).clip(lower=0)
            df['IVF_첫시도']     = (df['IVF 시술 횟수'] == 0).astype(int)
            df['IVF_실패_log']   = np.log1p(df['IVF_이전실패수'])
            df['IVF_성공이력']   = (df['IVF 임신 횟수'] > 0).astype(int)
            d = df['IVF 시술 횟수'].replace(6, 7).clip(lower=1)
            df['IVF_성공률_이력'] = (df['IVF 임신 횟수'].replace(6, 7) / d).clip(0, 1)

        # 교호작용 피처 (행 내부 연산)
        if '시술 당시 나이' in df.columns and '이식된 배아 수' in df.columns:
            df['나이_이식배아_교호'] = df['시술 당시 나이'] * df['이식된 배아 수']

        if '시술 당시 나이' in df.columns and '단일 배아 이식 여부' in df.columns:
            df['나이_SET_교호'] = df['시술 당시 나이'] * df['단일 배아 이식 여부']
            df['고령_SET']      = ((df['시술 당시 나이'] >= 3) & (df['단일 배아 이식 여부'] == 1)).astype(int)

        if '시술 시기 코드_te' in df.columns and '시술 당시 나이' in df.columns:
            df['클리닉_나이_교호']      = df['시술 시기 코드_te'] * (df['시술 당시 나이'] + 1)
            df['클리닉te_나이연속_교호'] = df['시술 시기 코드_te'] * df.get('나이_연속값', 38.5)

        if '배아 이식 경과일' in df.columns and '이식된 배아 수' in df.columns:
            df['블라스토_최적이식'] = (
                (df['배아 이식 경과일'] == 5) & df['이식된 배아 수'].isin([1, 2])
            ).astype(int)

        if '미세주입된 난자 수' in df.columns and '혼합된 난자 수' in df.columns:
            df['ICSI_비율'] = (df['미세주입된 난자 수'] / df['혼합된 난자 수'].clip(lower=1)).clip(0, 1)

        # PGT 복합 점수
        pgt = [c for c in ['PGS 시술 여부', 'PGD 시술 여부',
                            '착상 전 유전 검사 사용 여부', '착상 전 유전 진단 사용 여부'] if c in df.columns]
        if pgt:
            df['착상전검사_복합'] = df[pgt].sum(axis=1).clip(0, 1)

        # 공여난자 교호작용
        if '난자 출처' in df.columns:
            df['공여난자_사용'] = (df['난자 출처'] == 1).astype(int)
            if '나이_연속값' in df.columns:
                df['공여난자_나이_교호'] = df['공여난자_사용'] * df['나이_연속값']
                df['공여난자_고령완화']  = df['공여난자_사용'] * df['나이_40이상']

        # 이식 품질 종합 점수
        if '배아 이식 경과일' in df.columns and '이식된 배아 수' in df.columns:
            day_s = df['배아 이식 경과일'].map({5: 1.0, 4: 0.8, 3: 0.6, -1: 0.3}).fillna(0.5)
            emb_s = df['이식된 배아 수'].apply(
                lambda x: 1.0 if x in [1, 2] else (0.8 if x == 3 else (0.3 if x == 0 else 0.7))
            )
            df['이식_품질점수'] = day_s * emb_s

        # ── 추가 교호작용 피처 ────────────────────────────────────
        # 나이 × 이식 경과일 (고령일수록 배반포 이식 효과가 더 중요)
        if '시술 당시 나이' in df.columns and '배아 이식 경과일' in df.columns:
            df['나이_이식일_교호'] = df['시술 당시 나이'] * df['배아 이식 경과일'].clip(lower=0)

        # 나이 × 수정률 (고령일수록 수정률의 영향이 더 큼)
        if '나이_연속값' in df.columns and '수정률' in df.columns:
            df['나이_수정률_교호'] = df['나이_연속값'] * df['수정률']

        # 나이 × 총 생성 배아 수 (고령일수록 배아 수 영향 다름)
        if '나이_연속값' in df.columns and '총 생성 배아 수' in df.columns:
            df['나이_배아수_교호'] = df['나이_연속값'] * np.log1p(df['총 생성 배아 수'].clip(lower=0))

        # 이식배아 수 × 이식 경과일 (최적 조합 명시)
        if '이식된 배아 수' in df.columns and '배아 이식 경과일' in df.columns:
            df['이식배아_경과일_교호'] = df['이식된 배아 수'] * df['배아 이식 경과일'].clip(lower=0)

        # 총 시술 횟수 × 나이 (많이 시도할수록 나이 영향 복합)
        if '총 시술 횟수' in df.columns and '시술 당시 나이' in df.columns:
            df['시술횟수_나이_교호'] = df['총 시술 횟수'] * df['시술 당시 나이']

        # 동결배아 × 이식 경과일 (FER은 보통 5일 배반포)
        if '동결 배아 사용 여부' in df.columns and '배아 이식 경과일' in df.columns:
            df['FER_이식일_교호'] = df['동결 배아 사용 여부'] * df['배아 이식 경과일'].clip(lower=0)

        # 난자 수 구간 (EDA 기반 비선형 구간)
        if '수집된 신선 난자 수' in df.columns:
            df['난자수_최적구간'] = df['수집된 신선 난자 수'].between(10, 17).astype(int)
            df['난자수_부족']     = (df['수집된 신선 난자 수'] <= 3).astype(int)

        # 총 출산 vs 총 임신 차이 (유산 경험 간접 지표)
        if '총 임신 횟수' in df.columns and '총 출산 횟수' in df.columns:
            df['유산_추정수'] = (df['총 임신 횟수'].replace(6,7) - df['총 출산 횟수'].replace(6,7)).clip(lower=0)

        # IVF 성공률 × 나이 교호작용
        if 'IVF_성공률_이력' in df.columns and '나이_연속값' in df.columns:
            df['IVF성공률_나이_교호'] = df['IVF_성공률_이력'] * df['나이_연속값']

    # ── DI 전용 피처 ─────────────────────────────────────────────
    else:
        if 'DI 시술 횟수' in df.columns and '총 시술 횟수' in df.columns:
            d = df['총 시술 횟수'].replace(6, 7).clip(lower=1)
            df['DI_시술비중'] = (df['DI 시술 횟수'].replace(6, 7) / d).clip(0, 1)

        if 'DI 시술 횟수' in df.columns and 'DI 임신 횟수' in df.columns:
            d = df['DI 시술 횟수'].replace(6, 7).clip(lower=1)
            df['DI_성공률']    = (df['DI 임신 횟수'].replace(6, 7) / d).clip(0, 1)
            att = df['DI 시술 횟수'].replace(6, 7).clip(0)
            suc = df['DI 임신 횟수'].replace(6, 7).clip(0)
            df['DI_이전실패수'] = (att - suc).clip(lower=0)
            df['DI_실패_log']  = np.log1p(df['DI_이전실패수'])
            df['DI_성공이력']  = (df['DI 임신 횟수'] > 0).astype(int)
            df['DI_첫시도']   = (df['DI 시술 횟수'] == 0).astype(int)

        if '정자 출처' in df.columns:
            df['공여정자_사용'] = (df['정자 출처'] == 1).astype(int)
            if '나이_연속값' in df.columns:
                df['나이_공여정자_교호'] = df['나이_연속값'] * df['공여정자_사용']

        if '시술 시기 코드_te' in df.columns and '나이_연속값' in df.columns:
            df['클리닉te_나이연속_교호'] = df['시술 시기 코드_te'] * df['나이_연속값']

    # inf/nan 정리
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0)
    return df

ivf_train = add_features(ivf_train, is_ivf=True);  ivf_test = add_features(ivf_test,  is_ivf=True)
di_train  = add_features(di_train,  is_ivf=False);  di_test  = add_features(di_test,   is_ivf=False)

ivf_feat_cols = [c for c in ivf_train.columns if c not in [TARGET, ID_COL]]
di_feat_cols  = [c for c in di_train.columns  if c not in [TARGET, ID_COL]]
log(f"  IVF 피처 수: {len(ivf_feat_cols)}개")
log(f"  DI  피처 수: {len(di_feat_cols)}개")

# ════════════════════════════════════════════════════════════════
# 4. Optuna 하이퍼파라미터 최적화 (IVF LGB)
# ════════════════════════════════════════════════════════════════
log("\n" + "=" * 60)
log("★ 4. Optuna 최적화 (30 trials, 3-fold)")
log("=" * 60)

def optuna_lgb(train_df, feat_cols, n_trials=30, cv_folds=3):
    X = train_df[feat_cols].values
    y = train_df[TARGET].values

    def objective(trial):
        p = {
            'objective': 'binary', 'metric': 'auc',
            'verbosity': -1, 'n_jobs': -1, 'random_state': 42,
            'learning_rate': 0.05, 'n_estimators': 1500, 'bagging_freq': 5,
            'num_leaves':        trial.suggest_categorical('num_leaves', [63, 127, 255, 511]),
            'min_child_samples': trial.suggest_categorical('min_child_samples', [30, 50, 100, 200]),
            'feature_fraction':  trial.suggest_float('feature_fraction', 0.6, 0.95, step=0.05),
            'bagging_fraction':  trial.suggest_float('bagging_fraction', 0.7, 0.95, step=0.05),
            'reg_alpha':         trial.suggest_float('reg_alpha', 0.0, 1.5),
            'reg_lambda':        trial.suggest_float('reg_lambda', 0.1, 3.0),
        }
        skf  = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        aucs = []
        for tr_i, val_i in skf.split(X, y):
            m = lgb.LGBMClassifier(**p)
            m.fit(X[tr_i], y[tr_i],
                  eval_set=[(X[val_i], y[val_i])],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
            aucs.append(roc_auc_score(y[val_i], m.predict_proba(X[val_i])[:, 1]))
        return np.mean(aucs)

    study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log(f"  Best Optuna AUC: {study.best_value:.5f}")
    log(f"  Best params   : {study.best_params}")
    return study.best_params

best_p = optuna_lgb(ivf_train, ivf_feat_cols, n_trials=50, cv_folds=3)

IVF_LGB_PARAMS = {
    'objective': 'binary', 'metric': 'auc',
    'learning_rate': 0.03, 'n_estimators': 5000,
    'random_state': 42, 'verbose': -1, 'n_jobs': -1, 'bagging_freq': 5,
    'num_leaves':        best_p.get('num_leaves', 127),
    'min_child_samples': best_p.get('min_child_samples', 100),
    'feature_fraction':  best_p.get('feature_fraction', 0.8),
    'bagging_fraction':  best_p.get('bagging_fraction', 0.8),
    'reg_alpha':         best_p.get('reg_alpha', 0.1),
    'reg_lambda':        best_p.get('reg_lambda', 0.5),
}

log("\n  [DI Optuna 최적화]")
best_di_p = optuna_lgb(di_train, di_feat_cols, n_trials=30, cv_folds=3)

DI_LGB_PARAMS = {
    'objective': 'binary', 'metric': 'auc',
    'learning_rate': 0.05, 'max_depth': 5,
    'n_estimators': 1000, 'random_state': 42, 'verbose': -1, 'n_jobs': -1, 'bagging_freq': 5,
    'num_leaves':        best_di_p.get('num_leaves', 31),
    'min_child_samples': best_di_p.get('min_child_samples', 100),
    'feature_fraction':  best_di_p.get('feature_fraction', 0.8),
    'bagging_fraction':  best_di_p.get('bagging_fraction', 0.8),
    'reg_alpha':         best_di_p.get('reg_alpha', 0.5),
    'reg_lambda':        best_di_p.get('reg_lambda', 2.0),
}
IVF_XGB_PARAMS = {
    'objective': 'binary:logistic', 'eval_metric': 'auc',
    'learning_rate': 0.05, 'max_depth': 6, 'n_estimators': 3000,
    'min_child_weight': 50, 'subsample': 0.8, 'colsample_bytree': 0.8,
    'reg_alpha': 0.1, 'reg_lambda': 1.0, 'early_stopping_rounds': 100,
    'random_state': 42, 'tree_method': 'hist', 'n_jobs': -1,
}
DI_XGB_PARAMS = {
    'objective': 'binary:logistic', 'eval_metric': 'auc',
    'learning_rate': 0.05, 'max_depth': 4, 'n_estimators': 1000,
    'min_child_weight': 100, 'subsample': 0.8, 'colsample_bytree': 0.8,
    'reg_alpha': 0.5, 'reg_lambda': 2.0, 'early_stopping_rounds': 100,
    'random_state': 42, 'tree_method': 'hist', 'n_jobs': -1,
}
IVF_CB_PARAMS = {
    'iterations': 3000, 'learning_rate': 0.05, 'depth': 6,
    'l2_leaf_reg': 3, 'border_count': 128, 'random_seed': 42,
    'eval_metric': 'AUC', 'verbose': False,
    'thread_count': -1, 'early_stopping_rounds': 100,
}
DI_CB_PARAMS = {
    'iterations': 1500, 'learning_rate': 0.05, 'depth': 5,
    'l2_leaf_reg': 5, 'border_count': 128, 'random_seed': 42,
    'eval_metric': 'AUC', 'verbose': False,
    'thread_count': -1, 'early_stopping_rounds': 100,
}

# ════════════════════════════════════════════════════════════════
# 5. 모델 학습 함수
# ════════════════════════════════════════════════════════════════
def train_lgb_oof(train_df, test_df, feat_cols, params, name):
    X, y, Xt = train_df[feat_cols].values, train_df[TARGET].values, test_df[feat_cols].values
    oof = np.zeros(len(train_df)); tp = np.zeros(len(test_df)); aucs = []
    imp = pd.DataFrame({'feature': feat_cols})
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    log(f"\n  [LGB-{name}] {N_FOLDS}-Fold")
    log(f"  {'Fold':>4}  {'Train':>8}  {'Valid':>8}  {'Iter':>6}")
    log("  " + "-" * 36)
    for fold, (ti, vi) in enumerate(skf.split(X, y), 1):
        m = lgb.LGBMClassifier(**params)
        m.fit(X[ti], y[ti], eval_set=[(X[ti], y[ti]), (X[vi], y[vi])],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
        vp = m.predict_proba(X[vi])[:, 1]; oof[vi] = vp
        tp += m.predict_proba(Xt)[:, 1] / N_FOLDS
        va = roc_auc_score(y[vi], vp); ta = roc_auc_score(y[ti], m.predict_proba(X[ti])[:, 1])
        aucs.append(va); imp[f'f{fold}'] = m.feature_importances_
        log(f"  {fold:>4}  {ta:>8.4f}  {va:>8.4f}  {m.best_iteration_:>6}")
    oa = roc_auc_score(y, oof)
    log(f"  OOF AUC: {oa:.5f}  ±{np.std(aucs):.5f}")
    imp['importance'] = imp[[f'f{i}' for i in range(1, N_FOLDS+1)]].mean(axis=1)
    imp = imp[['feature', 'importance']].sort_values('importance', ascending=False)
    return oof, tp, imp, oa

def train_xgb_oof(train_df, test_df, feat_cols, params, name):
    X  = train_df[feat_cols].values.astype(np.float32)
    y  = train_df[TARGET].values
    Xt = test_df[feat_cols].values.astype(np.float32)
    oof = np.zeros(len(train_df)); tp = np.zeros(len(test_df)); aucs = []
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    log(f"\n  [XGB-{name}] {N_FOLDS}-Fold")
    log(f"  {'Fold':>4}  {'Train':>8}  {'Valid':>8}")
    log("  " + "-" * 26)
    for fold, (ti, vi) in enumerate(skf.split(X, y), 1):
        m = xgb.XGBClassifier(**params, verbosity=0)
        m.fit(X[ti], y[ti], eval_set=[(X[vi], y[vi])], verbose=False)
        vp = m.predict_proba(X[vi])[:, 1]; oof[vi] = vp
        tp += m.predict_proba(Xt)[:, 1] / N_FOLDS
        va = roc_auc_score(y[vi], vp); ta = roc_auc_score(y[ti], m.predict_proba(X[ti])[:, 1])
        aucs.append(va)
        log(f"  {fold:>4}  {ta:>8.4f}  {va:>8.4f}")
    oa = roc_auc_score(y, oof)
    log(f"  OOF AUC: {oa:.5f}  ±{np.std(aucs):.5f}")
    return oof, tp, oa

def train_cb_oof(train_df, test_df, feat_cols, params, name):
    X  = train_df[feat_cols].values.astype(np.float32)
    y  = train_df[TARGET].values
    Xt = test_df[feat_cols].values.astype(np.float32)
    oof = np.zeros(len(train_df)); tp = np.zeros(len(test_df)); aucs = []
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    log(f"\n  [CB-{name}] {N_FOLDS}-Fold")
    log(f"  {'Fold':>4}  {'Train':>8}  {'Valid':>8}")
    log("  " + "-" * 26)
    for fold, (ti, vi) in enumerate(skf.split(X, y), 1):
        m = CatBoostClassifier(**params)
        m.fit(X[ti], y[ti], eval_set=(X[vi], y[vi]), use_best_model=True)
        vp = m.predict_proba(X[vi])[:, 1]; oof[vi] = vp
        tp += m.predict_proba(Xt)[:, 1] / N_FOLDS
        va = roc_auc_score(y[vi], vp); ta = roc_auc_score(y[ti], m.predict_proba(X[ti])[:, 1])
        aucs.append(va)
        log(f"  {fold:>4}  {ta:>8.4f}  {va:>8.4f}")
    oa = roc_auc_score(y, oof)
    log(f"  OOF AUC: {oa:.5f}  ±{np.std(aucs):.5f}")
    return oof, tp, oa

def optimize_blend(oofs, y, n_restarts=50):
    n = len(oofs); best_auc = -1; best_w = np.ones(n) / n
    rng = np.random.RandomState(42)
    def neg_auc(w):
        w = np.abs(w); w /= (w.sum() + 1e-12)
        return -roc_auc_score(y, sum(wi * o for wi, o in zip(w, oofs)))
    for _ in range(n_restarts):
        w0 = rng.dirichlet(np.ones(n))
        try:
            r = minimize(neg_auc, w0, method='SLSQP',
                         bounds=[(0, 1)] * n,
                         constraints={'type': 'eq', 'fun': lambda w: sum(np.abs(w)) - 1},
                         options={'ftol': 1e-9, 'maxiter': 1000})
            if -r.fun > best_auc:
                best_auc = -r.fun; w = np.abs(r.x); best_w = w / (w.sum() + 1e-12)
        except Exception:
            pass
    return best_w, best_auc

# ════════════════════════════════════════════════════════════════
# 6. 학습 실행
# ════════════════════════════════════════════════════════════════
log("\n" + "=" * 60)
log("★ 5. 학습 실행 (LGB + XGB + CatBoost)")
log("=" * 60)

ivf_lgb_oof, ivf_lgb_tp, ivf_imp, ivf_lgb_auc = train_lgb_oof(ivf_train, ivf_test, ivf_feat_cols, IVF_LGB_PARAMS, 'IVF')
ivf_xgb_oof, ivf_xgb_tp, ivf_xgb_auc          = train_xgb_oof(ivf_train, ivf_test, ivf_feat_cols, IVF_XGB_PARAMS, 'IVF')
ivf_cb_oof,  ivf_cb_tp,  ivf_cb_auc            = train_cb_oof(ivf_train,  ivf_test, ivf_feat_cols, IVF_CB_PARAMS,  'IVF')

di_lgb_oof, di_lgb_tp, di_imp, di_lgb_auc = train_lgb_oof(di_train, di_test, di_feat_cols, DI_LGB_PARAMS, 'DI')
di_xgb_oof, di_xgb_tp, di_xgb_auc         = train_xgb_oof(di_train, di_test, di_feat_cols, DI_XGB_PARAMS, 'DI')
di_cb_oof,  di_cb_tp,  di_cb_auc           = train_cb_oof(di_train,  di_test, di_feat_cols, DI_CB_PARAMS,  'DI')

log("\n  [IVF 블렌딩 최적화]")
ivf_w, ivf_blend_auc = optimize_blend([ivf_lgb_oof, ivf_xgb_oof, ivf_cb_oof], ivf_train[TARGET].values)
log(f"  LGB={ivf_w[0]:.3f} XGB={ivf_w[1]:.3f} CB={ivf_w[2]:.3f}  →  AUC={ivf_blend_auc:.5f}")

log("\n  [DI 블렌딩 최적화]")
di_w, di_blend_auc = optimize_blend([di_lgb_oof, di_xgb_oof, di_cb_oof], di_train[TARGET].values)
log(f"  LGB={di_w[0]:.3f} XGB={di_w[1]:.3f} CB={di_w[2]:.3f}  →  AUC={di_blend_auc:.5f}")

ivf_oof = ivf_w[0]*ivf_lgb_oof + ivf_w[1]*ivf_xgb_oof + ivf_w[2]*ivf_cb_oof
ivf_tp  = ivf_w[0]*ivf_lgb_tp  + ivf_w[1]*ivf_xgb_tp  + ivf_w[2]*ivf_cb_tp
di_oof  = di_w[0]*di_lgb_oof   + di_w[1]*di_xgb_oof   + di_w[2]*di_cb_oof
di_tp   = di_w[0]*di_lgb_tp    + di_w[1]*di_xgb_tp    + di_w[2]*di_cb_tp

train_all   = pd.concat([
    ivf_train[[ID_COL, TARGET]].assign(pred=ivf_oof),
    di_train[[ID_COL, TARGET]].assign(pred=di_oof),
])
overall_auc = roc_auc_score(train_all[TARGET], train_all['pred'])

log(f"\n{'='*60}")
log(f"  IVF  LGB:{ivf_lgb_auc:.5f}  XGB:{ivf_xgb_auc:.5f}  CB:{ivf_cb_auc:.5f}  Blend:{ivf_blend_auc:.5f}")
log(f"  DI   LGB:{di_lgb_auc:.5f}  XGB:{di_xgb_auc:.5f}  CB:{di_cb_auc:.5f}  Blend:{di_blend_auc:.5f}")
log(f"  전체 OOF AUC : {overall_auc:.5f}")
log(f"{'='*60}")

# ════════════════════════════════════════════════════════════════
# 7. 피처 중요도 시각화
# ════════════════════════════════════════════════════════════════
def plot_importance(imp_df, title, path, top_n=30):
    top = imp_df.head(top_n)
    fig, ax = plt.subplots(figsize=(11, top_n * 0.35 + 1))
    ax.barh(top['feature'][::-1], top['importance'][::-1], color='#6C8EBF', edgecolor='white')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Feature Importance')
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    log(f"  저장: {path}")

plot_importance(ivf_imp, 'IVF 피처 중요도 Top 30 (v6)', os.path.join(ROOT, 'models', 'v6_ivf_importance.png'), 30)
plot_importance(di_imp,  'DI  피처 중요도 Top 20 (v6)', os.path.join(ROOT, 'models', 'v6_di_importance.png'),  20)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('OOF 예측 확률 분포 (v6)', fontsize=13, fontweight='bold')
for ax, oof, tr, nm in zip(axes, [ivf_oof, di_oof], [ivf_train, di_train], ['IVF', 'DI']):
    yv = tr[TARGET].values
    ax.hist(oof[yv==0], bins=50, alpha=0.6, label='실패', color='#FF6B6B', density=True)
    ax.hist(oof[yv==1], bins=50, alpha=0.6, label='성공', color='#4ECDC4', density=True)
    ax.set_title(f'{nm} OOF 분포'); ax.set_xlabel('예측 확률'); ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(ROOT, 'models', 'v6_oof_distributions.png'), dpi=150, bbox_inches='tight')
plt.close()

# ════════════════════════════════════════════════════════════════
# 8. 제출 파일 생성
# ════════════════════════════════════════════════════════════════
log("\n" + "=" * 60)
log("6. 제출 파일 생성")
log("=" * 60)

pred_all = pd.concat([
    ivf_test[[ID_COL]].assign(probability=ivf_tp),
    di_test[[ID_COL]].assign(probability=di_tp),
], ignore_index=True)

submission = sample_sub[[ID_COL]].merge(pred_all, on=ID_COL, how='left')
submission['probability'] = submission['probability'].fillna(train_all['pred'].mean()).clip(0, 1)
submission.to_csv(os.path.join(ROOT, 'submission', 'submission_v6.csv'), index=False)

log(f"  컬럼  : {submission.columns.tolist()}")
log(f"  shape : {submission.shape}")
log(f"  Min/Mean/Max : {submission['probability'].min():.4f} / {submission['probability'].mean():.4f} / {submission['probability'].max():.4f}")
log(f"  결측값 : {submission['probability'].isnull().sum()}")
log(f"\n  완료! → submission/submission_v6.csv  (OOF AUC={overall_auc:.5f})")

save_log()
