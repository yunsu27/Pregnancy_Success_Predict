# [012] 010 파라미터 + n_estimators 5000
#   IVF OOF 0.73808 (→) | DI OOF 0.68535 (→) | 전체 OOF 0.73999
#   best_iter ~1000 유지 — n_estimators 3000으로 충분했음
# ================================================================

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import warnings
import os
import json

warnings.filterwarnings('ignore')
os.makedirs('processed', exist_ok=True)
os.makedirs('model_output', exist_ok=True)

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

TARGET = '임신 성공 여부'
ID_COL = 'ID'
N_FOLDS = 5

# ════════════════════════════════════════════════════════════════
# 1. 데이터 로드
# ════════════════════════════════════════════════════════════════
print("=" * 60)
print("1. 데이터 로드")
print("=" * 60)

# 1. 현재 실행 중인 main.py의 위치를 기준으로 절대 경로 생성
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# 2. 데이터 파일 로드
try:
    train      = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    test       = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
    sample_sub = pd.read_csv(os.path.join(DATA_DIR, 'sample_submission.csv'))
    
    print("=" * 60)
    print("데이터 로드 성공")
    print(f"Train shape: {train.shape}")
    print(f"Test shape:  {test.shape}")
    print(f"  타겟 분포 — 성공: {train[TARGET].mean()*100:.1f}% / 실패: {(1-train[TARGET].mean())*100:.1f}%")
    print("=" * 60)

except FileNotFoundError as e:
    print(f"파일을 찾을 수 없습니다. 경로를 확인해주세요: {e}")

# ════════════════════════════════════════════════════════════════
# 2. 전처리  (Data Leakage 방지 — 이 섹션은 수정하지 마세요)
# ════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("2. 전처리")
print("=" * 60)

# ── 2-1. 제거 컬럼 ───────────────────────────────────────────────
# 결측률 극도로 높거나 분산=0에 가까운 컬럼 제거
DROP_COLS = [
    '난자 해동 경과일',                        # 결측 99.4%
    '배아 해동 경과일',                        # 결측 84.3%
    '임신 시도 또는 마지막 임신 경과 연수',     # 결측 96.3%
    '불임 원인 - 여성 요인',                   # 분산 ≈ 0
    '불임 원인 - 자궁경부 문제',
    '불임 원인 - 정자 농도',
    '불임 원인 - 정자 면역학적 요인',
    '불임 원인 - 정자 운동성',
    '불임 원인 - 정자 형태',
]
drop_cols = [c for c in DROP_COLS if c in train.columns]
train.drop(columns=drop_cols, inplace=True)
test.drop(columns=[c for c in drop_cols if c in test.columns], inplace=True)
print(f"  제거 컬럼: {len(drop_cols)}개")

# ── 2-2. IVF / DI 분리 ───────────────────────────────────────────
# IVF(체외수정)와 DI(인공수정)는 사용 피처 구조가 근본적으로 달라 분리 학습
ivf_train = train[train['시술 유형'] == 'IVF'].copy().reset_index(drop=True)
di_train  = train[train['시술 유형'] == 'DI'].copy().reset_index(drop=True)
ivf_test  = test[test['시술 유형'] == 'IVF'].copy().reset_index(drop=True)
di_test   = test[test['시술 유형'] == 'DI'].copy().reset_index(drop=True)
print(f"  IVF — Train: {len(ivf_train):,}건 / Test: {len(ivf_test):,}건")
print(f"  DI  — Train: {len(di_train):,}건  / Test: {len(di_test):,}건")

# ── 2-3. 결측치 처리 ─────────────────────────────────────────────
# ✅ train 중앙값 계산 후 저장 → test는 train 중앙값으로 채움 (Leakage 방지)
def handle_missing(df, train_medians=None, is_train=True, is_ivf=True):
    df = df.copy()

    # PGS/PGD: 기록 없음 = 미시행 = 0
    for col in ['PGS 시술 여부', 'PGD 시술 여부',
                '착상 전 유전 검사 사용 여부', '착상 전 유전 진단 사용 여부']:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # DI 배아 관련: 구조적 결측 = 0 (DI는 체외 배아 없음)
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

    # IVF 경과일: -1 = 동결 배아 사용(신선 배아가 아님)을 모델이 구분하도록
    if is_ivf:
        for col in ['난자 채취 경과일', '난자 혼합 경과일', '배아 이식 경과일']:
            if col in df.columns:
                df[col] = df[col].fillna(-1)

    # 나머지 수치형: train이면 중앙값 계산, test이면 train 중앙값 사용
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude  = [TARGET, ID_COL] if is_train else [ID_COL]
    num_cols = [c for c in num_cols if c not in exclude and df[c].isnull().sum() > 0]

    if is_train:
        medians = {}
        for col in num_cols:
            fill_val      = df[col].median() if is_ivf else 0
            medians[col]  = fill_val
            df[col]       = df[col].fillna(fill_val)
        return df, medians
    else:
        for col in num_cols:
            df[col] = df[col].fillna(train_medians.get(col, 0))
        return df, None

ivf_train, ivf_medians = handle_missing(ivf_train, is_train=True,  is_ivf=True)
di_train,  di_medians  = handle_missing(di_train,  is_train=True,  is_ivf=False)
ivf_test,  _           = handle_missing(ivf_test,  train_medians=ivf_medians, is_train=False, is_ivf=True)
di_test,   _           = handle_missing(di_test,   train_medians=di_medians,  is_train=False, is_ivf=False)

# ── 2-4. 범주형 인코딩 ───────────────────────────────────────────
# ✅ 하드코딩 매핑 또는 train 기준 매핑만 사용 (Leakage 방지)

# 순서형: 도메인 지식 기반 하드코딩 매핑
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

def encode_nominal(train_df, test_df):
    train_df, test_df = train_df.copy(), test_df.copy()

    # 시술 시기 코드 — train 기준 Label Encoding
    if '시술 시기 코드' in train_df.columns:
        m = {v: i for i, v in enumerate(sorted(train_df['시술 시기 코드'].dropna().unique()))}
        train_df['시술 시기 코드'] = train_df['시술 시기 코드'].map(m).fillna(-1).astype(int)
        test_df['시술 시기 코드']  = test_df['시술 시기 코드'].map(m).fillna(-1).astype(int)

    # 배란 유도 유형 — 하드코딩
    if '배란 유도 유형' in train_df.columns:
        m = {'생식선 자극 호르몬':0,'세트로타이드 (억제제)':1,'기록되지 않은 시행':2,'알 수 없음':-1}
        train_df['배란 유도 유형'] = train_df['배란 유도 유형'].map(m).fillna(-1).astype(int)
        test_df['배란 유도 유형']  = test_df['배란 유도 유형'].map(m).fillna(-1).astype(int)

    # 난자/정자 출처 — 하드코딩
    if '난자 출처' in train_df.columns:
        m = {'본인 제공':0,'기증 제공':1,'알 수 없음':-1}
        train_df['난자 출처'] = train_df['난자 출처'].map(m).fillna(-1).astype(int)
        test_df['난자 출처']  = test_df['난자 출처'].map(m).fillna(-1).astype(int)

    if '정자 출처' in train_df.columns:
        m = {'배우자 제공':0,'기증 제공':1,'배우자 및 기증 제공':2,'미할당':-1}
        train_df['정자 출처'] = train_df['정자 출처'].map(m).fillna(-1).astype(int)
        test_df['정자 출처']  = test_df['정자 출처'].map(m).fillna(-1).astype(int)

    # 특정 시술 유형 — train 기준 Label Encoding (test 미등장 카테고리 → -1)
    if '특정 시술 유형' in train_df.columns:
        m = {v: i for i, v in enumerate(sorted(train_df['특정 시술 유형'].dropna().unique()))}
        train_df['특정 시술 유형'] = train_df['특정 시술 유형'].map(m).fillna(-1).astype(int)
        test_df['특정 시술 유형']  = test_df['특정 시술 유형'].map(m).fillna(-1).astype(int)

    # 배아 생성 주요 이유 — "현재 시술용" 포함 여부만 이진 추출 (행 내부 연산)
    if '배아 생성 주요 이유' in train_df.columns:
        for df in [train_df, test_df]:
            df['배아_현재시술용'] = df['배아 생성 주요 이유'].fillna('').str.contains('현재 시술용').astype(int)
        train_df.drop(columns=['배아 생성 주요 이유'], inplace=True)
        test_df.drop(columns=['배아 생성 주요 이유'], inplace=True)

    # 시술 유형 — 이진
    if '시술 유형' in train_df.columns:
        train_df['시술 유형'] = (train_df['시술 유형'] == 'IVF').astype(int)
        test_df['시술 유형']  = (test_df['시술 유형'] == 'IVF').astype(int)

    # 잔여 object 컬럼 제거
    for df in [train_df, test_df]:
        obj = [c for c in df.select_dtypes('object').columns if c not in [ID_COL, TARGET]]
        if obj:
            df.drop(columns=obj, inplace=True)

    return train_df, test_df

for ds in [ivf_train, ivf_test, di_train, di_test]:
    ds = encode_ordinal(ds)
ivf_train = encode_ordinal(ivf_train)
ivf_test  = encode_ordinal(ivf_test)
di_train  = encode_ordinal(di_train)
di_test   = encode_ordinal(di_test)

ivf_train, ivf_test = encode_nominal(ivf_train, ivf_test)
di_train,  di_test  = encode_nominal(di_train,  di_test)

# 컬럼 일치 검증
for name, tr, te in [('IVF', ivf_train, ivf_test), ('DI', di_train, di_test)]:
    tr_cols = set(c for c in tr.columns if c not in [TARGET, ID_COL])
    te_cols = set(c for c in te.columns if c not in [ID_COL])
    diff = tr_cols.symmetric_difference(te_cols)
    status = '✅ 일치' if not diff else f'⚠ 불일치: {diff}'
    print(f"  [{name}] Train {len(tr_cols)}개 / Test {len(te_cols)}개 → {status}")

# ════════════════════════════════════════════════════════════════
# ★ 3. 피처 엔지니어링  (자유롭게 수정하세요)
# ════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("★ 3. 피처 엔지니어링")
print("=" * 60)

def add_features(df, is_ivf=True):
    """
    파생 피처 추가 함수
    ✅ 규칙: 행(row) 내부 연산만 허용 — df['C'] = df['A'] + df['B'] 형태
    ❌ 금지: 여러 행의 통계(평균, 이동평균 등) 사용
    """
    df = df.copy()

    # ── 공통 피처 ────────────────────────────────────────────────
    # 누적 임신 성공률 (총 임신 / 총 시술)
    if '총 시술 횟수' in df.columns and '총 임신 횟수' in df.columns:
        denom = df['총 시술 횟수'].replace(6, 7).clip(lower=1)
        df['누적_임신성공률'] = (df['총 임신 횟수'].replace(6, 7) / denom).clip(0, 1)

    # 누적 출산 성공률 (총 출산 / 총 임신)
    if '총 임신 횟수' in df.columns and '총 출산 횟수' in df.columns:
        denom = df['총 임신 횟수'].replace(6, 7).clip(lower=1)
        df['누적_출산성공률'] = (df['총 출산 횟수'].replace(6, 7) / denom).clip(0, 1)

    # 클리닉 충성도 (클리닉 내 시술 / 총 시술)
    if '클리닉 내 총 시술 횟수' in df.columns and '총 시술 횟수' in df.columns:
        denom = df['총 시술 횟수'].replace(6, 7).clip(lower=1)
        df['클리닉_충성도'] = (df['클리닉 내 총 시술 횟수'].replace(6, 7) / denom).clip(0, 1)

    # 첫 시술 여부
    if '총 시술 횟수' in df.columns:
        df['초시술_여부'] = (df['총 시술 횟수'] == 0).astype(int)

    # 출산 경험 여부
    if '총 출산 횟수' in df.columns:
        df['출산경험_여부'] = (df['총 출산 횟수'] > 0).astype(int)

    # ── IVF 전용 피처 ────────────────────────────────────────────
    if is_ivf:
        # 수정률 (생성 배아 / 혼합 난자)
        if '총 생성 배아 수' in df.columns and '혼합된 난자 수' in df.columns:
            df['수정률'] = (df['총 생성 배아 수'] / df['혼합된 난자 수'].clip(lower=1)).clip(0, 1)

        # ICSI 수정률
        if '미세주입에서 생성된 배아 수' in df.columns and '미세주입된 난자 수' in df.columns:
            df['ICSI_수정률'] = (df['미세주입에서 생성된 배아 수'] / df['미세주입된 난자 수'].clip(lower=1)).clip(0, 1)

        # 이식률 (이식 배아 / 생성 배아)
        if '이식된 배아 수' in df.columns and '총 생성 배아 수' in df.columns:
            df['이식률'] = (df['이식된 배아 수'] / df['총 생성 배아 수'].clip(lower=1)).clip(0, 1)

        # 저장률 (저장 배아 / 생성 배아)
        if '저장된 배아 수' in df.columns and '총 생성 배아 수' in df.columns:
            df['저장률'] = (df['저장된 배아 수'] / df['총 생성 배아 수'].clip(lower=1)).clip(0, 1)

        # 배아 총 활용률 ((이식+저장) / 생성)
        if all(c in df.columns for c in ['총 생성 배아 수', '이식된 배아 수', '저장된 배아 수']):
            denom = df['총 생성 배아 수'].clip(lower=1)
            df['배아_총활용률'] = ((df['이식된 배아 수'] + df['저장된 배아 수']) / denom).clip(0, 1)

        # 이식 경과일 관련
        if '배아 이식 경과일' in df.columns:
            df['이식일_최적구간'] = df['배아 이식 경과일'].isin([4, 5]).astype(int)  # 성공률 최고 구간
            df['이식일_3일']     = (df['배아 이식 경과일'] == 3).astype(int)
            df['이식일_결측']    = (df['배아 이식 경과일'] == -1).astype(int)
            df['배반포_추정']    = (df['배아 이식 경과일'] == 5).astype(int)         # 5일차 = 배반포

        # 동결 배아 시술 여부
        if '동결 배아 사용 여부' in df.columns:
            df['FER_시술'] = df['동결 배아 사용 여부'].astype(int)

    # ── DI 전용 피처 ─────────────────────────────────────────────
    else:
        if 'DI 시술 횟수' in df.columns and '총 시술 횟수' in df.columns:
            denom = df['총 시술 횟수'].replace(6, 7).clip(lower=1)
            df['DI_시술비중'] = (df['DI 시술 횟수'].replace(6, 7) / denom).clip(0, 1)

        if 'DI 임신 횟수' in df.columns and 'DI 시술 횟수' in df.columns:
            denom = df['DI 시술 횟수'].replace(6, 7).clip(lower=1)
            df['DI_임신성공률'] = (df['DI 임신 횟수'].replace(6, 7) / denom).clip(0, 1)

    # ── ★ 추가 파생변수 ─────────────────────────────────
    # 공통 (IVF + DI)
    # 불임 원인 복잡도 — 원인 개수 합산
    cause_cols = [c for c in df.columns if '불임 원인' in c]
    if cause_cols:
        df['불임_원인_복잡도'] = df[cause_cols].sum(axis=1)

    if is_ivf:
        # 고품질 배아 복합 — 이식률 × 저장률 (Top30 20위)
        if '이식률' in df.columns and '저장률' in df.columns:
            df['고품질_배아_복합'] = df['이식률'] * df['저장률']

        # 이식저장 비율 — 즉시 이식 vs 보존 성향 (Top30 14위)
        if '이식된 배아 수' in df.columns and '저장된 배아 수' in df.columns:
            df['이식저장_비율'] = (
                df['이식된 배아 수'] /
                (df['이식된 배아 수'] + df['저장된 배아 수'] + 1)
            )

    # inf 처리
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0)

    return df

ivf_train = add_features(ivf_train, is_ivf=True)
ivf_test  = add_features(ivf_test,  is_ivf=True)
di_train  = add_features(di_train,  is_ivf=False)
di_test   = add_features(di_test,   is_ivf=False)

ivf_feat_cols = [c for c in ivf_train.columns if c not in [TARGET, ID_COL]]
di_feat_cols  = [c for c in di_train.columns  if c not in [TARGET, ID_COL]]
print(f"  IVF 피처 수: {len(ivf_feat_cols)}개")
print(f"  DI  피처 수: {len(di_feat_cols)}개")

# ════════════════════════════════════════════════════════════════
# ★ 4. 하이퍼파라미터  (자유롭게 수정하세요)
# ════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("★ 4. 모델 학습")
print("=" * 60)

IVF_PARAMS = {
    'objective':          'binary',
    'metric':             'auc',
    'learning_rate':      0.014510982884850523,
    'num_leaves':         74,
    'max_depth':          5,
    'min_child_samples':  30,
    'feature_fraction':   0.6260743191091039,
    'bagging_fraction':   0.8215637747338831,
    'bagging_freq':       5,
    'reg_alpha':          0.1843285917035358,
    'reg_lambda':         2.1946720009716385,
    'n_estimators':       5000,    # 3000 → 5000
    'random_state':       42,
    'verbose':            -1,
    'n_jobs':             -1,
}

DI_PARAMS = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.05,
    'num_leaves': 15,
    'max_depth': 4,
    'min_child_samples': 50,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'reg_alpha': 0.5,
    'reg_lambda': 2.0,
    'n_estimators': 500,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1,
}

# ════════════════════════════════════════════════════════════════
# ★ 5. 모델 학습  (다른 모델로 교체하려면 이 함수를 수정하세요)
# ════════════════════════════════════════════════════════════════
def train_oof(train_df, test_df, feat_cols, params, model_name):
    X      = train_df[feat_cols].values
    y      = train_df[TARGET].values
    X_test = test_df[feat_cols].values

    oof_preds  = np.zeros(len(train_df))
    test_preds = np.zeros(len(test_df))
    fold_aucs  = []
    importances = pd.DataFrame({'feature': feat_cols})

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    print(f"\n  [{model_name}] {N_FOLDS}-Fold OOF 학습")
    print(f"  {'Fold':>4}  {'Train AUC':>10}  {'Valid AUC':>10}  {'Best Iter':>10}")
    print("  " + "-" * 44)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr,  y_tr  = X[tr_idx],  y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_tr, y_tr), (X_val, y_val)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=-1),
            ],
        )

        val_pred = model.predict_proba(X_val)[:, 1]
        tr_pred  = model.predict_proba(X_tr)[:, 1]
        oof_preds[val_idx] = val_pred
        test_preds += model.predict_proba(X_test)[:, 1] / N_FOLDS

        tr_auc  = roc_auc_score(y_tr,  tr_pred)
        val_auc = roc_auc_score(y_val, val_pred)
        fold_aucs.append(val_auc)
        importances[f'fold_{fold}'] = model.feature_importances_

        print(f"  {fold:>4}  {tr_auc:>10.4f}  {val_auc:>10.4f}  {model.best_iteration_:>10}")

    oof_auc = roc_auc_score(y, oof_preds)
    print(f"  " + "-" * 44)
    print(f"  OOF AUC: {oof_auc:.5f}  |  Fold 평균: {np.mean(fold_aucs):.5f} ± {np.std(fold_aucs):.5f}")

    fold_cols = [f'fold_{i}' for i in range(1, N_FOLDS + 1)]
    importances['importance'] = importances[fold_cols].mean(axis=1)
    importances = importances[['feature', 'importance']].sort_values('importance', ascending=False)

    return oof_preds, test_preds, importances, oof_auc

ivf_oof, ivf_test_pred, ivf_imp, ivf_auc = train_oof(ivf_train, ivf_test, ivf_feat_cols, IVF_PARAMS, 'IVF')
di_oof,  di_test_pred,  di_imp,  di_auc  = train_oof(di_train,  di_test,  di_feat_cols,  DI_PARAMS,  'DI')

# ── 전체 OOF AUC ─────────────────────────────────────────────────
train_all = pd.concat([
    ivf_train[[ID_COL, TARGET]].assign(pred=ivf_oof),
    di_train[[ID_COL, TARGET]].assign(pred=di_oof),
])
overall_auc = roc_auc_score(train_all[TARGET], train_all['pred'])

print(f"\n{'='*60}")
print(f"  IVF OOF AUC  : {ivf_auc:.5f}  (n={len(ivf_train):,})")
print(f"  DI  OOF AUC  : {di_auc:.5f}  (n={len(di_train):,})")
print(f"  전체 OOF AUC : {overall_auc:.5f}")
print(f"{'='*60}")

# ── 피처 중요도 시각화 ───────────────────────────────────────────
def plot_importance(imp_df, title, path, top_n=30):
    top = imp_df.head(top_n)
    fig, ax = plt.subplots(figsize=(11, top_n * 0.35 + 1))
    ax.barh(top['feature'][::-1], top['importance'][::-1], color='#6C8EBF', edgecolor='white')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Feature Importance')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  저장: {path}")

plot_importance(ivf_imp, 'IVF 피처 중요도 Top 30', 'model_output/ivf_importance.png', 30)
plot_importance(di_imp,  'DI  피처 중요도 Top 20', 'model_output/di_importance.png',  20)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('OOF 예측 확률 분포', fontsize=13, fontweight='bold')
for ax, oof, tr, name in zip(axes, [ivf_oof, di_oof], [ivf_train, di_train], ['IVF', 'DI']):
    yv = tr[TARGET].values
    ax.hist(oof[yv==0], bins=50, alpha=0.6, label='실패(0)', color='#FF6B6B', density=True)
    ax.hist(oof[yv==1], bins=50, alpha=0.6, label='성공(1)', color='#4ECDC4', density=True)
    ax.set_title(f'{name} OOF 분포')
    ax.set_xlabel('예측 확률')
    ax.legend()
plt.tight_layout()
plt.savefig('model_output/oof_distributions.png', dpi=150, bbox_inches='tight')
plt.close()

# ════════════════════════════════════════════════════════════════
# 6. 제출 파일 생성
# ════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("6. 제출 파일 생성")
print("=" * 60)

ivf_result = ivf_test[[ID_COL]].copy()
ivf_result['probability'] = ivf_test_pred

di_result = di_test[[ID_COL]].copy()
di_result['probability'] = di_test_pred

pred_all   = pd.concat([ivf_result, di_result], ignore_index=True)
submission = sample_sub[[ID_COL]].merge(pred_all, on=ID_COL, how='left')
submission['probability'] = submission['probability'].fillna(train_all['pred'].mean()).clip(0, 1)

submission.to_csv('submission.csv', index=False)

print(f"  컬럼       : {submission.columns.tolist()}")
print(f"  shape      : {submission.shape}")
print(f"  Min / Mean / Max : {submission['probability'].min():.4f} / {submission['probability'].mean():.4f} / {submission['probability'].max():.4f}")
print(f"  결측값     : {submission['probability'].isnull().sum()}")

print(f"\n{'='*60}")
print(f"✅ 완료!  →  submission.csv 제출하세요")
print(f"   IVF OOF AUC  : {ivf_auc:.5f}")
print(f"   DI  OOF AUC  : {di_auc:.5f}")
print(f"   전체 OOF AUC : {overall_auc:.5f}")
print(f"{'='*60}")