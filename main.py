
from flask import Flask, render_template, request, jsonify
import folium
from folium.plugins import HeatMap
import math
import numpy as np
import requests
import joblib
import pandas as pd
import os

from ml.aqi_calculator import calculate_sub_index
from ml.graph_generator import generate_aqi_subindex_graph

app = Flask(__name__, template_folder='templates')

# --- CONFIGURATION ---
AQI_API_KEY = "fb97dcbff00888fad5e6d42b936e5091a131085b"
MODEL_PATH = "ml/pollution_classifier.joblib"
MODEL_FEATURES = ['no2', 'so2', 'pm25', 'co', 'o3', 'pm10']

# --- LOAD THE TRAINED ML MODEL ---
try:
    pollution_model = joblib.load(MODEL_PATH)
    print("Successfully loaded the pollution source classifier model.")
except FileNotFoundError:
    print(f"WARNING: Model file not found at {MODEL_PATH}. Prediction features will be disabled.")
    pollution_model = None

# --- UTILITY: Ensure static directory exists ---
if not os.path.exists('static'):
    os.makedirs('static')

# --- DATA FETCHING AND PROCESSING ---
def get_station_data(station_id):
    """Fetches raw data for a single station from the WAQI API."""
    if not station_id:
        return None
    try:
        feed_url = f"https://api.waqi.info/feed/@{station_id}/?token={AQI_API_KEY}"
        response = requests.get(feed_url, timeout=10)
        response.raise_for_status()
        return response.json().get('data')
    except requests.RequestException as e:
        print(f"Error fetching data for station {station_id}: {e}")
        return None

def process_station_analysis(station_data):
    """
    Processes raw station data to calculate sub-indexes, generate a graph,
    and predict the pollution source.
    """
    if not station_data or not station_data.get('iaqi'):
        return None

    iaqi = station_data.get('iaqi', {})
    station_name = station_data.get('city', {}).get('name', f"Station @{station_data.get('idx')}")

    raw_concentrations = {
        'pm25': iaqi.get('pm25', {}).get('v'), 'pm10': iaqi.get('pm10', {}).get('v'),
        'so2': iaqi.get('so2', {}).get('v'), 'no2': iaqi.get('no2', {}).get('v'),
        'o3': iaqi.get('o3', {}).get('v'), 'co': iaqi.get('co', {}).get('v'),
    }

    sub_indexes = {
        'PM2.5': calculate_sub_index('pm25', raw_concentrations['pm25']),
        'PM10': calculate_sub_index('pm10', raw_concentrations['pm10']),
        'SO2': calculate_sub_index('so2', raw_concentrations['so2']),
        'NO2': calculate_sub_index('no2', raw_concentrations['no2']),
        'O3': calculate_sub_index('o3', raw_concentrations['o3']),
        'CO': calculate_sub_index('co', raw_concentrations['co']),
    }

    graph_path = generate_aqi_subindex_graph(station_name, sub_indexes)
    predicted_source = "Model Not Loaded"
    if pollution_model:
        model_input_data = {feat: [raw_concentrations.get(feat, 0) or 0] for feat in MODEL_FEATURES}
        df_input = pd.DataFrame(model_input_data)
        try:
            predicted_source = pollution_model.predict(df_input)[0]
        except Exception as e:
            print(f"Error during model prediction: {e}")
            predicted_source = "Prediction Error"

    return {
        "station_name": station_name, "overall_aqi": station_data.get('aqi'),
        "graph_path": graph_path, "predicted_source": predicted_source,
        "sub_indexes": {k: v for k, v in sub_indexes.items() if v > 0}
    }

# --- CORE GAUSSIAN PLUME MODEL FUNCTIONS ---
def calculate_destination(lat, lon, bearing, distance):
    R = 6371
    brng = math.radians(bearing)
    d = distance
    lat1, lon1 = math.radians(lat), math.radians(lon)
    lat2 = math.asin(math.sin(lat1) * math.cos(d / R) + math.cos(lat1) * math.sin(d / R) * math.cos(brng))
    lon2 = lon1 + math.atan2(math.sin(brng) * math.sin(d / R) * math.cos(lat1), math.cos(d / R) - math.sin(lat1) * math.sin(lat2))
    return math.degrees(lat2), math.degrees(lon2)

def get_dispersion_coeffs(stability_class, x):
    if x == 0: return 0, 0
    sigma_y = 0.08 * x * (1 + 0.0001 * x)**-0.5
    sigma_z = 0.06 * x * (1 + 0.0015 * x)**-0.5
    return sigma_y, sigma_z

# --- MAP GENERATION ---
def create_map_from_data(aqi_data, wind_speed_kmh, wind_direction_deg):
    if not aqi_data:
        return folium.Map(location=[20.5937, 78.9629], zoom_start=5)

    avg_lat = sum(float(d["lat"]) for d in aqi_data) / len(aqi_data)
    avg_lon = sum(float(d["lon"]) for d in aqi_data) / len(aqi_data)
    m = folium.Map(location=[avg_lat, avg_lon], zoom_start=9, tiles="CartoDB positron")

    heat_data = [[float(d["lat"]), float(d["lon"]), float(d["aqi"])] for d in aqi_data if d["aqi"] != "-"]
    HeatMap(heat_data, radius=25, blur=20).add_to(m)
    
    add_gaussian_plumes(m, aqi_data, wind_speed_kmh, wind_direction_deg)
    
    for data in aqi_data:
        folium.Marker(
            location=[float(data["lat"]), float(data["lon"])],
            popup=f"<b>{data.get('name', 'Station')}</b><br>AQI: {data.get('aqi', 'N/A')}",
            icon=folium.Icon(color="blue")
        ).add_to(m)
        
    return m

def add_gaussian_plumes(m, aqi_data, wind_speed_kmh, wind_direction_deg):
    """
    Generates and adds a continuous, trapezoidal Gaussian plume to the map.
    This provides a more realistic visualization of pollutant dispersion.
    """
    if wind_speed_kmh == 0: return

    for data in aqi_data:
        if data.get('aqi') == "-": continue
        
        start_lat, start_lon = float(data["lat"]), float(data["lon"])
        plume_bearing = wind_direction_deg
        
        # Define the segments of the plume
        distances_km = np.arange(0, 15.5, 0.5)
        
        # Calculate the points for the left and right edges of the plume
        plume_points_left = []
        plume_points_right = []

        for dist in distances_km:
            x = dist * 1000  # Convert distance to meters
            sigma_y, _ = get_dispersion_coeffs('D', x)
            plume_half_width_km = (2.15 * sigma_y) / 1000  # 2.15*sigma_y covers ~95% of the plume

            center_lat, center_lon = calculate_destination(start_lat, start_lon, plume_bearing, dist)
            
            left_bearing = (plume_bearing - 90) % 360
            right_bearing = (plume_bearing + 90) % 360
            
            left_point = calculate_destination(center_lat, center_lon, left_bearing, plume_half_width_km)
            right_point = calculate_destination(center_lat, center_lon, right_bearing, plume_half_width_km)
            
            plume_points_left.append(left_point)
            plume_points_right.append(right_point)

        # Create trapezoidal segments
        for i in range(len(plume_points_left) - 1):
            # Define the 4 corners of the trapezoid for this segment
            segment_coords = [
                plume_points_left[i],
                plume_points_right[i],
                plume_points_right[i+1],
                plume_points_left[i+1]
            ]
            
            # The further from the source, the lower the opacity
            opacity = 0.4 * (1 - (i / len(plume_points_left)))
            
            folium.Polygon(
                locations=segment_coords,
                color='purple',
                weight=0,
                fill=True,
                fill_color='purple',
                fill_opacity=opacity
            ).add_to(m)

# --- FLASK ROUTES ---
@app.route('/')
def map_page():
    return render_template('input.html')

@app.route('/analysis')
def analysis_page():
    # This logic is for the separate analysis page, it's okay for it to be slower.
    map_bounds_url = f"https://api.waqi.info/map/bounds/?latlng=8.4,68.7,37.6,97.4&token={AQI_API_KEY}"
    try:
        response = requests.get(map_bounds_url, timeout=10)
        response.raise_for_status()
        stations = response.json().get('data', [])
        stations = [s for s in stations if s.get('station', {}).get('name') and str(s.get('uid', '')).isdigit()]
    except requests.RequestException as e:
        print(f"Could not fetch station list for analysis page: {e}")
        stations = []
    return render_template('analysis.html', stations=stations)

@app.route('/fetch_live_data', methods=['POST'])
def fetch_live_data():
    """
    This is the corrected, fast-loading route.
    It only gets the list of stations, not their detailed data.
    """
    bounds = request.get_json()
    lat1, lon1, lat2, lon2 = bounds['_southWest']['lat'], bounds['_southWest']['lng'], bounds['_northEast']['lat'], bounds['_northEast']['lng']
    map_bounds_url = f"https://api.waqi.info/map/bounds/?latlng={lat1},{lon1},{lat2},{lon2}&token={AQI_API_KEY}"
    processed_stations = []
    try:
        response = requests.get(map_bounds_url, timeout=10)
        response.raise_for_status()
        stations_from_api = response.json().get('data', [])
        
        for station in stations_from_api:
            if not station.get('uid') or station.get('aqi') == '-':
                continue

            processed_stations.append({
                "uid": station.get('uid'),
                "lat": station['lat'], 
                "lon": station['lon'], 
                "aqi": station.get('aqi'),
                "name": station.get('station', {}).get('name'),
            })
    except requests.RequestException as e:
        return jsonify({"error": str(e)}), 500
    return jsonify(processed_stations)

@app.route('/generate', methods=['POST'])
def generate_map():
    try:
        wind_speed = float(request.form.get('wind_speed', 10))
        wind_direction = float(request.form.get('wind_direction', 270))
        
        form_data = request.form.to_dict(flat=False)
        station_keys = [key for key in form_data if key.startswith('station_')]
        num_stations = len(form_data.get('station_uid[]', [])) # Use a reliable field
        
        aqi_data = []
        for i in range(num_stations):
            station = {}
            for key in station_keys:
                clean_key = key.replace('station_', '').replace('[]', '')
                station[clean_key] = form_data[key][i]
            aqi_data.append(station)

        if not aqi_data:
            return "No station data provided.", 400

        m = create_map_from_data(aqi_data, wind_speed, wind_direction)
        map_html = m._repr_html_()
        
        return render_template('map_display.html', map_html=map_html)
    except (ValueError, TypeError) as e:
        return f"Invalid data provided: {e}", 400

@app.route('/generate_graph_and_predict', methods=['POST'])
def generate_graph_and_predict():
    """
    New endpoint that gets full data for ONE station, then generates a graph
    and runs a prediction. This is called when a user clicks "View Stats".
    """
    data = request.get_json()
    station_id = data.get('uid')
    if not station_id:
        return jsonify({"error": "No station ID (uid) provided"}), 400
    
    station_data = get_station_data(station_id)
    if not station_data:
        return jsonify({"error": f"Could not retrieve detailed data for station ID {station_id}."}), 404

    analysis_results = process_station_analysis(station_data)
    if not analysis_results:
        return jsonify({"error": "Failed to process station data for graph/prediction."}), 500

    return jsonify(analysis_results)

@app.route('/analyze_station', methods=['POST'])
def analyze_station():
    """Endpoint for the separate analysis page."""
    station_id = request.form.get('station_id')
    if not station_id:
        return jsonify({"error": "No station ID provided."}), 400
    
    station_data = get_station_data(station_id)
    if not station_data:
        return jsonify({"error": f"Could not retrieve data for station ID {station_id}."}), 404

    analysis_results = process_station_analysis(station_data)
    if not analysis_results:
        return jsonify({"error": "Failed to process station data. It may be incomplete."}), 500

    return jsonify(analysis_results)

if __name__ == "__main__":
    app.run(debug=True)
