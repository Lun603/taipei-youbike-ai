import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
import folium
from streamlit_folium import st_folium
from datetime import datetime

st.set_page_config(page_title="台北市 YouBike 2.0 缺車預測系統", layout="wide")

MRT_STATIONS = [
    (25.0478, 121.5170), (25.0419, 121.5438), (25.0330, 121.5654),
    (25.0522, 121.5204), (25.0513, 121.5440), (25.0422, 121.5083),
    (25.0263, 121.5229), (25.0149, 121.5342), (25.0630, 121.5201),
    (25.0835, 121.5674), (25.0510, 121.5772), (25.0549, 121.6069),
    (25.0339, 121.5435), (25.0174, 121.5411)
]

def calc_min_mrt_dist(lat, lng):
    lats = np.array([m[0] for m in MRT_STATIONS])
    lngs = np.array([m[1] for m in MRT_STATIONS])
    dlat = np.radians(lats - lat)
    dlng = np.radians(lngs - lng)
    a = np.sin(dlat / 2)**2 + np.cos(np.radians(lat)) * np.cos(np.radians(lats)) * np.sin(dlng / 2)**2
    return np.min(6371 * 2 * np.arcsin(np.sqrt(a)))

@st.cache_data(ttl=300)
def get_live_data():
    url = "https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json"
    data = requests.get(url, timeout=10).json()
    df = pd.DataFrame(data)
    df = df[['sno', 'sna', 'sarea', 'Quantity', 'available_rent_bikes', 'available_return_bikes', 'latitude', 'longitude', 'act']].rename(columns={
        'Quantity': 'tot',
        'available_rent_bikes': 'sbi',
        'available_return_bikes': 'bemp',
        'latitude': 'lat',
        'longitude': 'lng'
    })
    for col in ['tot', 'sbi', 'bemp', 'lat', 'lng', 'act']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['tot', 'sbi', 'bemp', 'lat', 'lng'])
    df = df[(df['act'] == 1) & (df['tot'] > 0)].copy()
    df['sbi_ratio'] = df['sbi'] / df['tot']
    df['dist_to_mrt'] = df.apply(lambda r: calc_min_mrt_dist(r['lat'], r['lng']), axis=1)
    return df

st.title("🚲 台北市 YouBike 2.0 借還車需求預測與熱點地圖")
st.markdown("結合即時公開數據與機器學習模型，預測**未來 1 小時**各站點之缺車風險。")

model = joblib.load("best_model.pkl")
df = get_live_data()

st.sidebar.header("預測條件設定")
districts = ["全台北市"] + sorted(df['sarea'].unique().tolist())
selected_district = st.sidebar.selectbox("選擇行政區", districts, index=districts.index("大安區") if "大安區" in districts else 0)

now = datetime.now()
pred_hour = st.sidebar.slider("模擬時段（幾點鐘）", 0, 23, now.hour)
is_weekend = st.sidebar.radio("平假日設定", ["平日 (週一至週五)", "假日 (週六、週日)"], index=1 if now.weekday() >= 5 else 0)
weekend_val = 1 if "假日" in is_weekend else 0
dayofweek_val = 5 if weekend_val == 1 else 2

df['hour'] = pred_hour
df['dayofweek'] = dayofweek_val
df['is_weekend'] = weekend_val

features = ['tot', 'sbi', 'bemp', 'sbi_ratio', 'hour', 'dayofweek', 'is_weekend', 'dist_to_mrt', 'lat', 'lng']
X_pred = df[features].astype(float)

df['pred_shortage'] = model.predict(X_pred)
df['shortage_prob'] = model.predict_proba(X_pred)[:, 1]

if selected_district != "全台北市":
    display_df = df[df['sarea'] == selected_district].copy()
else:
    display_df = df.copy()

col1, col2, col3 = st.columns(3)
col1.metric("監測站點總數", f"{len(display_df)} 站")
col2.metric("預測 1 小時後缺車站數", f"{int(display_df['pred_shortage'].sum())} 站")
col3.metric("平均缺車風險機率", f"{display_df['shortage_prob'].mean()*100:.1f}%")

m = folium.Map(location=[display_df['lat'].mean(), display_df['lng'].mean()], zoom_start=14)

for _, row in display_df.iterrows():
    is_short = row['pred_shortage'] == 1
    color = "red" if is_short else "green"
    status_text = "⚠️ 預測缺車" if is_short else "✅ 車位充足"
    popup_html = f"""
    <b>{row['sna']}</b><br>
    目前可借/總車位：{int(row['sbi'])} / {int(row['tot'])}<br>
    距離捷運站：{row['dist_to_mrt']:.2f} km<br>
    預測結果：{status_text} (風險: {row['shortage_prob']*100:.1f}%)
    """
    folium.CircleMarker(
        location=[row['lat'], row['lng']],
        radius=6,
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=0.7,
        popup=folium.Popup(popup_html, max_width=250)
    ).add_to(m)

st_folium(m, width=1100, height=550)

st.subheader("高風險缺車站點清單（Top 10）")
top_risk = display_df.sort_values('shortage_prob', ascending=False)[['sna', 'sarea', 'sbi', 'tot', 'dist_to_mrt', 'shortage_prob']].head(10)
top_risk.columns = ['站點名稱', '行政區', '目前可借', '總車格', '距捷運站(km)', '1小時後缺車機率']
top_risk['1小時後缺車機率'] = (top_risk['1小時後缺車機率'] * 100).round(1).astype(str) + '%'
st.dataframe(top_risk, use_container_width=True)