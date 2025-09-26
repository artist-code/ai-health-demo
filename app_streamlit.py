
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="AI 헬스케어 데모", layout="wide")

st.title("AI 헬스케어 데모 (시연용 · 오프라인)")
st.caption("NHANES + 웨어러블 데이터로 예측/권고를 시연합니다. 배포 없이 로컬에서 실행하세요.")

tab1, tab2 = st.tabs(["NHANES (현재 상태 평가)", "웨어러블 (하루 권고)"])

with tab1:
    st.subheader("1) NHANES 데이터 업로드 또는 샘플 사용")
    c1, c2, c3, c4 = st.columns(4)
    demo_file = c1.file_uploader("demographics.csv", type=["csv"])
    exam_file = c2.file_uploader("examination.csv", type=["csv"])
    lab_file  = c3.file_uploader("lab.csv", type=["csv"])
    life_file = c4.file_uploader("lifestyle.csv", type=["csv"])

    if demo_file and exam_file and lab_file and life_file:
        demo = pd.read_csv(demo_file)
        exam = pd.read_csv(exam_file)
        lab  = pd.read_csv(lab_file)
        life = pd.read_csv(life_file)
    else:
        st.info("샘플 데이터를 사용합니다. (data/nhanes/*)")
        demo = pd.read_csv("data/nhanes/demographics.csv")
        exam = pd.read_csv("data/nhanes/examination.csv")
        lab  = pd.read_csv("data/nhanes/lab.csv")
        life = pd.read_csv("data/nhanes/lifestyle.csv")

    # Merge
    if "SEQN" in demo and "SEQN" in exam and "SEQN" in lab and "SEQN" in life:
        df = demo.merge(exam, on="SEQN", how="inner") \
                 .merge(lab, on="SEQN", how="left") \
                 .merge(life, on="SEQN", how="left")
        st.write("병합 후 데이터 형태:", df.shape)
        st.dataframe(df.head(10))
    else:
        st.error("필수 키 컬럼 SEQN이 누락되었습니다.")
        st.stop()

    st.markdown("---")
    st.subheader("A. 분류: 고혈압 위험 예측(간단 예시)")
    if set(["SBP","DBP","BMI","AGE","SEX","WAIST","SODIUM_INTAKE","ACTIVITY_MIN"]).issubset(df.columns):
        df_cls = df.dropna(subset=["SBP","DBP","BMI"]).copy()
        df_cls["hypertension"] = ((df_cls["SBP"]>=130) | (df_cls["DBP"]>=80)).astype(int)
        features = ["AGE","SEX","BMI","WAIST","SODIUM_INTAKE","ACTIVITY_MIN"]
        X = df_cls[features].fillna(0)
        y = df_cls["hypertension"]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr); Xte_s = scaler.transform(Xte)
        clf = LogisticRegression(max_iter=1000).fit(Xtr_s, ytr)
        acc = clf.score(Xte_s, yte)
        st.metric("정확도(Accuracy)", f"{acc:.2%}")
    else:
        st.warning("필요 컬럼이 모자랍니다. (SBP/DBP/BMI/AGE/SEX/WAIST/SODIUM_INTAKE/ACTIVITY_MIN)")

    st.subheader("B. 회귀: HbA1c 예측(간단 예시)")
    if set(["HbA1c","AGE","SEX","BMI","WAIST","TRIGLYCERIDE","HDL","LDL"]).issubset(df.columns):
        df_reg = df.dropna(subset=["HbA1c","BMI","AGE"]).copy()
        Xr = df_reg[["AGE","SEX","BMI","WAIST","TRIGLYCERIDE","HDL","LDL"]].fillna(0)
        yr = df_reg["HbA1c"]
        Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        Xr_trs = scaler.fit_transform(Xr_tr); Xr_tes = scaler.transform(Xr_te)
        reg = LinearRegression().fit(Xr_trs, yr_tr)
        pred = reg.predict(Xr_tes)
        rmse = np.sqrt(np.mean((pred-yr_te)**2))
        st.metric("RMSE", f"{rmse:.3f}")
    else:
        st.warning("필요 컬럼이 모자랍니다. (HbA1c/AGE/SEX/BMI/WAIST/TRIGLYCERIDE/HDL/LDL)")

with tab2:
    st.subheader("2) 웨어러블 일자별 데이터 업로드 또는 샘플 사용")
    up = st.file_uploader("daily_activity.csv", type=["csv"])

    if up:
        wear = pd.read_csv(up, parse_dates=["date"])
    else:
        st.info("샘플 데이터를 사용합니다. (data/wearable/daily_activity.csv)")
        wear = pd.read_csv("data/wearable/daily_activity.csv", parse_dates=["date"])

    wear = wear.sort_values("date").reset_index(drop=True)
    st.write("데이터 형태:", wear.shape)
    st.dataframe(wear.head(10))

    needed = {"steps","sleep_hours","hr_rest"}
    if not needed.issubset(wear.columns):
        st.error("필수 컬럼(steps, sleep_hours, hr_rest)이 필요합니다.")
        st.stop()

    # Features
    wear["steps_1d_ago"] = wear["steps"].shift(1)
    wear["sleep_1d_ago"] = wear["sleep_hours"].shift(1)
    wear["hr_rest_1d_ago"] = wear["hr_rest"].shift(1)
    wear["steps_7d_mean"] = wear["steps"].rolling(7).mean()
    wear["sleep_7d_mean"] = wear["sleep_hours"].rolling(7).mean()
    wear = wear.dropna().reset_index(drop=True)

    target = "steps"
    feats = ["steps_1d_ago","sleep_1d_ago","hr_rest_1d_ago","steps_7d_mean","sleep_7d_mean"]

    # Train/test split (time-aware: no shuffle)
    split_idx = int(len(wear)*0.8)
    Xtr, Xte = wear.loc[:split_idx-1, feats], wear.loc[split_idx:, feats]
    ytr, yte = wear.loc[:split_idx-1, target], wear.loc[split_idx:, target]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    mae = np.mean(np.abs(pred - yte))
    rmse = np.sqrt(np.mean((pred - yte)**2))
    st.metric("MAE", f"{mae:,.0f}")
    st.metric("RMSE", f"{rmse:,.0f}")

    # Advice rule
    def make_advice(row):
        tips = []
        if row.get('sleep_1d_ago', 7) < 6.0:
            tips.append('오후 3시 이후 카페인 제한 + 가벼운 산책 10분')
        if row.get('hr_rest_1d_ago', 60) > 75:
            tips.append('수분 충분히, 격한 운동은 피하기')
        if row.get('steps_7d_mean', 8000) < 5000:
            tips.append('점심 이후 10분 걷기 알림 설정')
        if not tips:
            tips.append('평소대로! 가벼운 스트레칭 추가')
        return ' · '.join(tips)

    example = Xte.iloc[-1].to_dict()
    advice = make_advice(example)
    st.write("**권고 예시**:", advice)

    st.line_chart({"actual_steps": yte.values, "pred_steps": pred})
