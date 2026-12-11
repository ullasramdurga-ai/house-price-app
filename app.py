import http.server
import socketserver
import webbrowser
import urllib.parse
import threading
import json
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

# Load dataset and trained model from the same folder
folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "house_data.csv")
model = joblib.load(folder / "house_price_model.pkl")

# Build cascading location dictionary for browser dropdowns
location_tree = {}
for _, row in data[["state", "district", "area_type", "location_name"]].drop_duplicates().iterrows():
    st, dist, atype, loc = row["state"], row["district"], row["area_type"], row["location_name"]
    location_tree.setdefault(st, {}).setdefault(dist, {}).setdefault(atype, []).append(loc)

for st in location_tree:
    for dist in location_tree[st]:
        for atype in location_tree[st][dist]:
            location_tree[st][dist][atype] = sorted(list(set(location_tree[st][dist][atype])))

LOCATION_JSON = json.dumps(location_tree)

HTML_PAGE = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>India House Price Prediction</title>
<style>
  body {{ font-family: Arial, sans-serif; background: #f0f2f5; margin: 0; padding: 12px; color: #111; }}
  .card {{ max-width: 520px; margin: auto; background: #fff; padding: 16px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
  h2 {{ text-align: center; margin: 0 0 12px; font-size: 20px; color: #1b5e20; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }}
  label {{ font-size: 12px; font-weight: bold; display: block; margin-bottom: 4px; color: #333; }}
  select, input {{ width: 100%; padding: 8px; border: 1px solid #ccc; border-radius: 6px; font-size: 14px; box-sizing: border-box; }}
  button {{ width: 100%; padding: 12px; background: #2e7d32; color: #fff; font-size: 16px; font-weight: bold; border: none; border-radius: 6px; cursor: pointer; margin-top: 6px; }}
  button:hover {{ background: #1b5e20; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 14px; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
  th {{ background: #e8f5e9; }}
  .final {{ font-weight: bold; color: #0a7b3e; background: #f1f8e9; }}
  .red {{ color: #b42318; }}
  .map-box {{ margin-top: 16px; }}
  iframe {{ width: 100%; height: 280px; border: 1px solid #ccc; border-radius: 8px; }}
</style>
</head>
<body>
<div class="card">
  <h2>🏠 India House Price Prediction</h2>
  <div class="grid">
    <div><label>State</label><select id="state" onchange="updateDistricts()"></select></div>
    <div><label>District</label><select id="district" onchange="updateTypes()"></select></div>
    <div><label>Area Type</label><select id="area_type" onchange="updateLocations()"></select></div>
    <div><label>City / Village</label><select id="location_name"></select></div>
    <div><label>Area (sq.ft)</label><input type="number" id="area_sqft" value="1300"></div>
    <div><label>Bedrooms (BHK)</label><input type="number" id="bedrooms" value="3"></div>
    <div><label>Bathrooms</label><input type="number" id="bathrooms" value="2"></div>
    <div><label>Parking Spaces</label><input type="number" id="parking" value="1"></div>
  </div>
  <button onclick="predictPrice()">PREDICT PRICE & SHOW MAP</button>

  <div id="result"></div>

  <div class="map-box">
    <label id="map-label">📍 India Map Location</label>
    <iframe id="map-frame" loading="lazy" allowfullscreen></iframe>
  </div>
</div>

<script>
const locData = {LOCATION_JSON};
const stateSel = document.getElementById("state");
const distSel = document.getElementById("district");
const typeSel = document.getElementById("area_type");
const locSel = document.getElementById("location_name");

function init() {{
  const states = Object.keys(locData).sort();
  states.forEach(s => {{
    let opt = new Option(s, s);
    if (s === "KARNATAKA") opt.selected = true;
    stateSel.add(opt);
  }});
  updateDistricts();
  predictPrice();
}}

function updateDistricts() {{
  distSel.innerHTML = "";
  const dists = Object.keys(locData[stateSel.value]).sort();
  dists.forEach(d => {{
    let opt = new Option(d, d);
    if (d === "Yadgir") opt.selected = true;
    distSel.add(opt);
  }});
  updateTypes();
}}

function updateTypes() {{
  typeSel.innerHTML = "";
  const types = Object.keys(locData[stateSel.value][distSel.value]).sort();
  types.forEach(t => typeSel.add(new Option(t, t)));
  updateLocations();
}}

function updateLocations() {{
  locSel.innerHTML = "";
  const locs = locData[stateSel.value][distSel.value][typeSel.value];
  locs.forEach(l => locSel.add(new Option(l, l)));
}}

async function predictPrice() {{
  const params = new URLSearchParams({{
    state: stateSel.value,
    district: distSel.value,
    area_type: typeSel.value,
    location_name: locSel.value,
    area_sqft: document.getElementById("area_sqft").value,
    bedrooms: document.getElementById("bedrooms").value,
    bathrooms: document.getElementById("bathrooms").value,
    parking: document.getElementById("parking").value
  }});

  const res = await fetch("/predict?" + params.toString());
  const d = await res.json();

  document.getElementById("result").innerHTML = `
    <table>
      <tr><th>Attribute</th><th>Details</th></tr>
      <tr><td>Date</td><td>${{d.date}}</td></tr>
      <tr><td>Location</td><td>${{d.location_name}}, ${{d.district}} (${{d.state}})</td></tr>
      <tr><td>Area Type</td><td>${{d.area_type}}</td></tr>
      <tr><td>Size & Config</td><td>${{d.area_sqft}} sq.ft | ${{d.bedrooms}} BHK, ${{d.bathrooms}} Bath, ${{d.parking}} Park</td></tr>
      <tr><td>Original Price</td><td>₹${{d.orig_price}}</td></tr>
      <tr><td>Price Reduction</td><td class="red">- ₹${{d.reduction}}</td></tr>
      <tr class="final"><td>Final Estimated Price</td><td>₹${{d.final_price}}</td></tr>
      <tr><td>Rate per sq.ft</td><td>₹${{d.rate_sqft}} / sq.ft</td></tr>
    </table>
  `;

  const q = encodeURIComponent(d.district + " District, " + d.state + ", India");
  document.getElementById("map-label").innerText = "📍 India Map: " + d.district + " District, " + d.state;
  document.getElementById("map-frame").src = "https://google.com" + q + "&z=9&output=embed";
}}

init();
</script>
</body>
</html>
"""

class AppHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self.send_response(200)
            self.send_header("Content-type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif parsed.path == "/predict":
            qs = urllib.parse.parse_qs(parsed.query)
            state = qs["state"][0]
            district = qs["district"][0]
            area_type = qs["area_type"][0]
            location_name = qs["location_name"][0]
            area_sqft = float(qs["area_sqft"][0])
            bedrooms = int(qs["bedrooms"][0])
            bathrooms = int(qs["bathrooms"][0])
            parking = int(qs["parking"][0])

            new_house = pd.DataFrame({
                "state": [state],
                "district": [district],
                "area_type": [area_type],
                "location_name": [location_name],
                "area_sqft": [area_sqft],
                "bedrooms": [bedrooms],
                "bathrooms": [bathrooms],
                "parking": [parking]
            })

            pred = model.predict(new_house)[0]
            orig_price, reduction, final_price = pred[0], pred[1], pred[2]
            rate_sqft = final_price / area_sqft

            response = {
                "date": datetime.now().strftime("%d-%m-%Y"),
                "state": state,
                "district": district,
                "area_type": area_type,
                "location_name": location_name,
                "area_sqft": f"{area_sqft:,.0f}",
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "parking": parking,
                "orig_price": f"{orig_price:,.0f}",
                "reduction": f"{reduction:,.0f}",
                "final_price": f"{final_price:,.0f}",
                "rate_sqft": f"{rate_sqft:,.0f}"
            }

            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))

    def log_message(self, format, *args):
        pass

PORT = 8080
with socketserver.TCPServer(("", PORT), AppHandler) as httpd:
    url = f"http://127.0.0.1:{PORT}"
    print(f"Web App Running! Opening browser at {url} ...")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    httpd.serve_forever()
