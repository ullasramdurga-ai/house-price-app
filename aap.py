from datetime import datetime
from pathlib import Path
from geopy.geocoders import Nominatim
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import streamlit as st

# 1. ಪೇಜ್ ಸೆಟ್ಟಿಂಗ್ಸ್ (Page Configuration)
st.set_page_config(
    page_title="Smart Real Estate & Cost Estimator",
    page_icon="🏠",
    layout="wide",
)


# 2. ಡೇಟಾ ಲೋಡ್ ಮಾಡುವುದು ಮತ್ತು ಮಾಡೆಲ್ ಟ್ರೈನ್ ಮಾಡುವುದು
@st.cache_resource
def load_assets():
  folder = Path(__file__).resolve().parent
  data = pd.read_csv(folder / "house_data.csv")

  # ಇನ್‌ಪುಟ್ ವೈಶಿಷ್ಟ್ಯಗಳು (Input Features)
  input_cols = [
      "state",
      "district",
      "area_type",
      "location_name",
      "area_sqft",
      "bedrooms",
      "bathrooms",
      "parking",
  ]
  X = data[input_cols]

  # ಔಟ್‌ಪುಟ್ ಕಾಲಂಗಳು (ಇನ್‌ಪುಟ್ ಕಾಲಂಗಳನ್ನು ಹೊರತುಪಡಿಸಿ ಉಳಿದ 3 ಬೆಲೆ ಕಾಲಂಗಳು)
  target_cols = [col for col in data.columns if col not in input_cols]
  y = data[target_cols]

  cat_cols = ["state", "district", "area_type", "location_name"]
  preprocessor = ColumnTransformer(
      transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
      remainder="passthrough",
  )

  model = Pipeline(
      steps=[
          ("preprocessor", preprocessor),
          ("regressor", RandomForestRegressor(n_estimators=50, random_state=42)),
      ]
  )

  model.fit(X, y)
  return data, model


data, model = load_assets()

# Location Tree ತಯಾರಿಸುವುದು
location_tree = {}
for _, row in (
    data[["state", "district", "area_type", "location_name"]]
    .drop_duplicates()
    .iterrows()
):
  st_name, dist, atype, loc = (
      row["state"],
      row["district"],
      row["area_type"],
      row["location_name"],
  )
  location_tree.setdefault(st_name, {}).setdefault(dist, {}).setdefault(
      atype, []
  ).append(loc)


@st.cache_data
def get_coordinates(loc, dist, st_name):
  geolocator = Nominatim(user_agent="india_house_streamlit_app")
  try:
    location = geolocator.geocode(f"{loc}, {dist}, {st_name}, India")
    if not location:
      location = geolocator.geocode(f"{dist}, {st_name}, India")
    if location:
      return location.latitude, location.longitude
  except Exception:
    pass
  return None, None


# --- ಮುಖ್ಯ ಯೂಸರ್ ಇಂಟರ್‌ಫೇಸ್ (UI) ---
st.title("🏠 Smart Real Estate Price & Construction Cost Estimator")
st.markdown(
    "Predict property valuation, construction material costs, and view"
    " interactive location maps across India."
)

# ಸೈಡ್‌ಬಾರ್‌ನಲ್ಲಿ ಇನ್‌ಪುಟ್‌ಗಳು (Sidebar Inputs)
st.sidebar.header("📍 Property Details")

states = sorted(list(location_tree.keys()))
default_st_idx = states.index("KARNATAKA") if "KARNATAKA" in states else 0
selected_state = st.sidebar.selectbox("State", states, index=default_st_idx)

dists = sorted(list(location_tree[selected_state].keys()))
default_dist_idx = dists.index("Kalaburagi") if "Kalaburagi" in dists else 0
selected_dist = st.sidebar.selectbox("District", dists, index=default_dist_idx)

types = sorted(list(location_tree[selected_state][selected_dist].keys()))
selected_type = st.sidebar.selectbox("Area Type", types)

locs = sorted(location_tree[selected_state][selected_dist][selected_type])
selected_loc = st.sidebar.selectbox("City / Village", locs)

st.sidebar.header("🏗️ Dimensions & Facilities")
area = st.sidebar.number_input(
    "Area (sq.ft)", min_value=100.0, value=1300.0, step=50.0
)
bhk = st.sidebar.number_input(
    "Bedrooms (BHK)", min_value=1, max_value=15, value=3
)
bath = st.sidebar.number_input("Bathrooms", min_value=1, max_value=15, value=2)
park = st.sidebar.number_input(
    "Parking Spaces", min_value=0, max_value=10, value=1
)

# --- ಪ್ರೆಡಿಕ್ಷನ್ ಲೆಕ್ಕಾಚಾರ (Prediction Logic) ---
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
orig_price, reduction, final_price = pred[0], pred[1], pred[2]
rate_sqft = final_price / area

base_material_rate = 1250
material_cost = (area * base_material_rate) + (bath * 35000) + (park * 25000)
profit_margin = final_price - material_cost

# ಪ್ರಮುಖ ಮೆಟ್ರಿಕ್ಸ್ ಕಾರ್ಡ್‌ಗಳು (Top Metric Cards)
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Final Estimated Price", f"₹{final_price:,.0f}", f"- ₹{reduction:,.0f} off"
)
col2.metric("Est. Material Cost", f"₹{material_cost:,.0f}", "₹1,250 / sq.ft")
col3.metric("Rate per sq.ft", f"₹{rate_sqft:,.0f}")
col4.metric("Est. Land + Margin Value", f"₹{profit_margin:,.0f}")

st.divider()

# ಎರಡು ಕಾಲಂ ವಿನ್ಯಾಸ: ಎಡಭಾಗದಲ್ಲಿ ವಿವರಗಳು, ಬಲಭಾಗದಲ್ಲಿ ಮ್ಯಾಪ್
left_col, right_col = st.columns([1, 1])

with left_col:
  st.subheader("📋 Detailed Valuation Report")
  report_df = pd.DataFrame({
      "Attribute": [
          "Date",
          "Location",
          "Area Type",
          "Configuration",
          "Original Market Price",
          "Estimated Discount / Reduction",
          "Final Estimated Price",
          "Estimated Construction Material Cost",
      ],
      "Details": [
          datetime.now().strftime("%d-%m-%Y"),
          f"{selected_loc}, {selected_dist} ({selected_state})",
          selected_type,
          f"{bhk} BHK | {area:,.0f} sq.ft | {bath} Bath | {park} Parking",
          f"₹{orig_price:,.0f}",
          f"₹{reduction:,.0f}",
          f"₹{final_price:,.0f}",
          f"₹{material_cost:,.0f}",
      ],
  })
  st.table(report_df)

  # ಸ್ಮಾರ್ಟ್ ಸಲಹೆ (Smart Advisor Insight)
  st.subheader("💡 Smart Valuation Insight")
  ratio = material_cost / final_price if final_price > 0 else 0
  if ratio > 0.75:
    st.info(
        f"**High Construction Value:** Construction material cost accounts for"
        f" **{ratio*100:.1f}%** of the total price. Land value in"
        f" {selected_loc} is currently very affordable, making it ideal for"
        " self-construction."
    )
  else:
    st.success(
        f"**High Land Appreciation:** Construction accounts for only"
        f" **{ratio*100:.1f}%** of the price, indicating strong land value and"
        f" high demand in {selected_loc}."
    )

with right_col:
  st.subheader(f"🗺️ Location Map: {selected_loc}, {selected_dist}")
  lat, lon = get_coordinates(selected_loc, selected_dist, selected_state)
  if lat and lon:
    map_df = pd.DataFrame({"lat": [lat], "lon": [lon]})
    st.map(map_df, zoom=11)
  else:
    st.warning("Exact map coordinates not found for this location.")
  
