from datetime import datetime
from pathlib import Path
import folium
from geopy.geocoders import Nominatim
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(page_title="House Price & Material Estimator", page_icon="🏠", layout="wide")

st.title("🏠 ಮನೆಯ ಬೆಲೆ ಮತ್ತು ಮೆಟೀರಿಯಲ್ ವೆಚ್ಚದ ಅಂದಾಜು")
st.markdown("ಮನೆಯ ಅಂದಾಜು ಬೆಲೆ, ಕಟ್ಟಡ ಸಾಮಗ್ರಿಗಳ ವೆಚ್ಚ ಮತ್ತು ಲೈವ್ ಮ್ಯಾಪ್ ಅನ್ನು ಇಲ್ಲಿ ನೋಡಿ.")

@st.cache_resource
def load_and_train():
    folder = Path(__file__).resolve().parent
    data = pd.read_csv(folder / "house_data.csv")

    location_tree = {}
    for _, row in data[["state", "district", "area_type", "location_name"]].drop_duplicates().iterrows():
        st_name, dist, atype, loc = row["state"], row["district"], row["area_type"], row["location_name"]
        location_tree.setdefault(st_name, {}).setdefault(dist, {}).setdefault(atype, []).append(loc)

    # CSV ನಿಂದ ನೇರವಾಗಿ ಮಾಡೆಲ್ ತಯಾರಿಸುವುದು (No .pkl version error)
    features = ["state", "district", "area_type", "location_name", "area_sqft", "bedrooms", "bathrooms", "parking"]
    target_cols = [col for col in data.columns if col not in features]
    
    X = data[features]
    y = data[target_cols[:3]]

    cat_cols = ["state", "district", "area_type", "location_name"]
    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
        remainder="passthrough"
    )
    model = Pipeline([
        ("prep", preprocessor),
        ("reg", RandomForestRegressor(n_estimators=50, random_state=42))
    ])
    model.fit(X, y)
    return model, location_tree

model, location_tree = load_and_train()

st.sidebar.header("📍 ಸ್ಥಳ ಮತ್ತು ಮನೆಯ ವಿವರಗಳು")

states = sorted(list(location_tree.keys()))
default_state_idx = states.index("KARNATAKA") if "KARNATAKA" in states else 0
selected_state = st.sidebar.selectbox("ರಾಜ್ಯ (State)", states, index=default_state_idx)

dists = sorted(list(location_tree[selected_state].keys()))
default_dist_idx = dists.index("Kalaburagi") if "Kalaburagi" in dists else 0
selected_dist = st.sidebar.selectbox("ಜಿಲ್ಲೆ (District)", dists, index=default_dist_idx)

types = sorted(list(location_tree[selected_state][selected_dist].keys()))
selected_type = st.sidebar.selectbox("ಪ್ರದೇಶದ ವಿಧ (Area Type)", types)

locs = sorted(location_tree[selected_state][selected_dist][selected_type])
selected_loc = st.sidebar.selectbox("ನಗರ / ಗ್ರಾಮ (City / Village)", locs)

st.sidebar.markdown("---")
area = st.sidebar.number_input("ವಿಸ್ತೀರ್ಣ (Area sq.ft)", min_value=100.0, value=1300.0, step=50.0)
bhk = st.sidebar.number_input("ಬೆಡ್‌ರೂಮ್‌ಗಳು (BHK)", min_value=1, max_value=15, value=3, step=1)
bath = st.sidebar.number_input("ಬಾತ್‌ರೂಮ್‌ಗಳು (Bathrooms)", min_value=1, max_value=15, value=2, step=1)
park = st.sidebar.number_input("ಪಾರ್ಕಿಂಗ್ (Parking Spaces)", min_value=0, max_value=10, value=1, step=1)
quality = st.sidebar.selectbox(
    "ಮೆಟೀರಿಯಲ್ ಗುಣಮಟ್ಟ (Quality)",
    ["Basic (₹1,050/sq.ft)", "Standard (₹1,250/sq.ft)", "Premium (₹1,600/sq.ft)"],
    index=1,
)

new_house = pd.DataFrame({
    "state": [selected_state],
    "district": [selected_dist],
    "area_type": [selected_type],
    "location_name": [selected_loc],
    "area_sqft": [area],
    "bedrooms": [bhk],
    "bathrooms": [bath],
    "parking": [park],
})

pred = model.predict(new_house)[0]
if len(pred) >= 3:
    orig_price, reduction, final_price = pred[0], pred[1], pred[2]
else:
    final_price = pred[0]
    orig_price = final_price * 1.05
    reduction = orig_price - final_price

rate_sqft = final_price / area

rate_map = {
    "Basic (₹1,050/sq.ft)": 1050,
    "Standard (₹1,250/sq.ft)": 1250,
    "Premium (₹1,600/sq.ft)": 1600,
}
base_material_rate = rate_map[quality]
material_cost = (area * base_material_rate) + (bath * 35000) + (park * 25000)

col1, col2 = st.columns([1.1, 1])

with col1:
    st.subheader("📊 ಬೆಲೆ ಮತ್ತು ಮೆಟೀರಿಯಲ್ ವಿವರ")
    m1, m2 = st.columns(2)
    m1.metric("ಅಂತಿಮ ಅಂದಾಜು ಬೆಲೆ", f"₹{final_price:,.0f}", f"-₹{reduction:,.0f} ರಿಯಾಯಿತಿ")
    m2.metric("ಅಂದಾಜು ಮೆಟೀರಿಯಲ್ ವೆಚ್ಚ", f"₹{material_cost:,.0f}", f"₹{base_material_rate}/sq.ft")

    summary_df = pd.DataFrame({
        "ವಿವರ (Attribute)": [
            "ದಿನಾಂಕ (Date)", "ಸ್ಥಳ (Location)", "ಪ್ರದೇಶದ ವಿಧ (Area Type)",
            "ಬೆಡ್‌ರೂಮ್ (BHK)", "ವಿಸ್ತೀರ್ಣ & ಸೌಲಭ್ಯ", "ಮೂಲ ಬೆಲೆ (Original Price)",
            "ಬೆಲೆ ಕಡಿತ (Reduction)", "ಅಂತಿಮ ಬೆಲೆ (Final Price)",
            "ಮೆಟೀರಿಯಲ್ ವೆಚ್ಚ (Material Cost)", "ಪ್ರತಿ ಚದರ ಅಡಿ ದರ (Rate/sq.ft)",
        ],
        "ಮಾಹಿತಿ (Details)": [
            datetime.now().strftime("%d-%m-%Y"),
            f"{selected_loc}, {selected_dist} ({selected_state})",
            selected_type, f"{bhk} BHK",
            f"{area:,.0f} sq.ft | {bath} Bath, {park} Park",
            f"₹{orig_price:,.0f}", f"- ₹{reduction:,.0f}",
            f"₹{final_price:,.0f}", f"₹{material_cost:,.0f}",
            f"₹{rate_sqft:,.0f} / sq.ft",
        ],
    })
    st.table(summary_df)

with col2:
    st.subheader(f"🗺️ ಆನ್‌ಲೈನ್ ಮ್ಯಾಪ್: {selected_loc}, {selected_dist}")

    @st.cache_data
    def get_coords(loc, dist, st_name):
        geolocator = Nominatim(user_agent="india_house_online_web_app")
        location = geolocator.geocode(f"{loc}, {dist}, {st_name}, India")
        if not location:
            location = geolocator.geocode(f"{dist}, {st_name}, India")
        return (location.latitude, location.longitude) if location else (20.5937, 78.9629)

    lat, lon = get_coords(selected_loc, selected_dist, selected_state)

    m = folium.Map(location=[lat, lon], zoom_start=12)
    folium.Marker(
        [lat, lon],
        popup=f"<b>{selected_loc}</b><br>ಬೆಲೆ: ₹{final_price:,.0f}<br>ಮೆಟೀರಿಯಲ್: ₹{material_cost:,.0f}",
        tooltip=f"{selected_loc}, {selected_dist}",
        icon=folium.Icon(color="green", icon="home"),
    ).add_to(m)

    st_folium(m, width=550, height=450)
