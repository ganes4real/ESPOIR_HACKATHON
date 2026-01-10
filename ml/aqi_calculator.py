
import numpy as np

# US EPA AQI Breakpoints
# Format: (pollutant, unit): [(low_conc, high_conc, low_aqi, high_aqi), ...]
AQI_BREAKPOINTS = {
    ('pm25', 'µg/m³'): [
        (0.0, 12.0, 0, 50), (12.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200), (150.5, 250.4, 201, 300), (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500)
    ],
    ('pm10', 'µg/m³'): [
        (0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
        (255, 354, 151, 200), (355, 424, 201, 300), (425, 504, 301, 400),
        (505, 604, 401, 500)
    ],
    ('co', 'ppm'): [
        (0.0, 4.4, 0, 50), (4.5, 9.4, 51, 100), (9.5, 12.4, 101, 150),
        (12.5, 15.4, 151, 200), (15.5, 30.4, 201, 300), (30.5, 40.4, 301, 400),
        (40.5, 50.4, 401, 500)
    ],
    ('so2', 'ppb'): [
        (0, 35, 0, 50), (36, 75, 51, 100), (76, 185, 101, 150),
        (186, 304, 151, 200), (305, 604, 201, 300), (605, 804, 301, 400),
        (805, 1004, 401, 500)
    ],
    ('no2', 'ppb'): [
        (0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150),
        (361, 649, 151, 200), (650, 1249, 201, 300), (1250, 1649, 301, 400),
        (1650, 2049, 401, 500)
    ],
    ('o3', 'ppb'): [
        (0, 54, 0, 50), (55, 70, 51, 100), (71, 85, 101, 150),
        (86, 105, 151, 200), (106, 200, 201, 300)
        # O3 has different tables for 8hr and 1hr, this is a simplification
    ]
}

def calculate_sub_index(pollutant, concentration):
    """Calculates the AQI sub-index for a single pollutant."""
    if concentration is None or np.isnan(concentration):
        return 0
        
    # Find the correct pollutant key (e.g., 'pm25' matches ('pm25', 'µg/m³'))
    pollutant_key = next((key for key in AQI_BREAKPOINTS if key[0] == pollutant), None)
    if not pollutant_key:
        return 0 # Pollutant not supported

    breakpoints = AQI_BREAKPOINTS[pollutant_key]
    
    for C_low, C_high, I_low, I_high in breakpoints:
        if C_low <= concentration <= C_high:
            # Linear interpolation formula for AQI
            sub_index = ((I_high - I_low) / (C_high - C_low)) * (concentration - C_low) + I_low
            return int(round(sub_index))
            
    # If concentration is off the charts, return the max value
    if concentration > breakpoints[-1][1]:
        return breakpoints[-1][3]
        
    return 0 # Should not be reached if concentration is positive
