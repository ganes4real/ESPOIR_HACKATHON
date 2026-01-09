from flask import Flask, render_template, request
import folium
from folium.plugins import HeatMap
import math
import numpy as np

app = Flask(__name__)

# --- CORE MODEL FUNCTIONS ---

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
    sigma_y = 0.08 * x
    sigma_z = 0.06 * x
    return sigma_y, sigma_z

# --- MAP GENERATION (FOR FINAL OUTPUT) ---

def create_map_from_data(aqi_data, wind_speed_kmh, wind_direction_deg):
    """Creates the final Folium map object from the user-provided data."""
    if not aqi_data:
        return folium.Map(location=[20.5937, 78.9629], zoom_start=5, tiles="CartoDB positron")

    avg_lat = sum(d["lat"] for d in aqi_data) / len(aqi_data)
    avg_lon = sum(d["lon"] for d in aqi_data) / len(aqi_data)
    m = folium.Map(location=[avg_lat, avg_lon], zoom_start=9, tiles="CartoDB positron")

    heat_data = [[d["lat"], d["lon"], d["aqi"]] for d in aqi_data]
    HeatMap(heat_data, radius=25, blur=20).add_to(m)
    
    add_gaussian_plumes(m, aqi_data, wind_speed_kmh, wind_direction_deg)
    add_wind_vectors(m, aqi_data, wind_speed_kmh, wind_direction_deg)

    for data in aqi_data:
        popup_html = f"<b>{data.get('name', 'Station')}</b><br>AQI: {data.get('aqi', 'N/A')}"
        folium.Marker(
            location=[data["lat"], data["lon"]],
            popup=popup_html,
            icon=folium.Icon(color="blue")
        ).add_to(m)
        
    return m

def add_gaussian_plumes(m, aqi_data, wind_speed_kmh, wind_direction_deg):
    source_bearing = (wind_direction_deg + 180) % 360
    for data in aqi_data:
        lat, lon = data["lat"], data["lon"]
        plume_points = []
        for distance_km in np.arange(0.5, 15, 0.5):
            x = distance_km * 1000
            sigma_y, _ = get_dispersion_coeffs('D', x)
            plume_width_km = 3 * sigma_y / 1000
            center_lat, center_lon = calculate_destination(lat, lon, source_bearing, distance_km)
            left_bearing, right_bearing = (source_bearing - 90) % 360, (source_bearing + 90) % 360
            left_lat, left_lon = calculate_destination(center_lat, center_lon, left_bearing, plume_width_km / 2)
            right_lat, right_lon = calculate_destination(center_lat, center_lon, right_bearing, plume_width_km / 2)
            if len(plume_points) > 0:
                folium.Polygon(
                    locations=[plume_points[-1][0], (left_lat, left_lon), (right_lat, right_lon), plume_points[-1][1]],
                    color='purple', weight=1, fill=True, fill_color='purple', fill_opacity=0.1
                ).add_to(m)
            plume_points.append([(left_lat, left_lon), (right_lat, right_lon)])

def add_wind_vectors(m, aqi_data, wind_speed, wind_direction):
    for data in aqi_data:
        lat, lon = data["lat"], data["lon"]
        end_lat, end_lon = calculate_destination(lat, lon, wind_direction, wind_speed / 5)
        folium.PolyLine(locations=[(lat, lon), (end_lat, end_lon)], color='green', weight=3, opacity=0.8).add_to(m)

# --- FLASK ROUTES ---

@app.route('/')
def index():
    """Renders the data input page. The map is now created entirely by the frontend."""
    return render_template('input.html')

@app.route('/generate', methods=['POST'])
def generate_map():
    """Generates the pollution map based on form data and renders the map display page."""
    try:
        wind_speed = float(request.form.get('wind_speed', 10))
        wind_direction = float(request.form.get('wind_direction', 270))
        
        aqi_data = []
        station_lats = request.form.getlist('station_lat[]')
        station_lons = request.form.getlist('station_lon[]')
        station_aqis = request.form.getlist('station_aqi[]')
        station_names = request.form.getlist('station_name[]')

        for i in range(len(station_lats)):
            if station_lats[i] and station_lons[i] and station_aqis[i]:
                aqi_data.append({
                    "lat": float(station_lats[i]),
                    "lon": float(station_lons[i]),
                    "aqi": int(station_aqis[i]),
                    "name": station_names[i] if i < len(station_names) and station_names[i] else f"Station {i+1}"
                })

        if not aqi_data:
            return "No station data provided. Please go back and enter at least one station.", 400

        m = create_map_from_data(aqi_data, wind_speed, wind_direction)
        map_html = m._repr_html_()
        
        return render_template('map_display.html', map_html=map_html)

    except (ValueError, TypeError) as e:
        return f"Invalid data provided. Please ensure all inputs are numbers. Error: {e}", 400

if __name__ == "__main__":
    app.run(debug=True)