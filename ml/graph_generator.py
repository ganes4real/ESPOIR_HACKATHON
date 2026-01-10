
import matplotlib.pyplot as plt
import seaborn as sns
import os
import uuid

def generate_aqi_subindex_graph(station_name, sub_index_data):
    """
    Generates a bar chart of pollutants vs. their AQI sub-index.
    
    Args:
        station_name (str): The name of the station for the chart title.
        sub_index_data (dict): A dictionary where keys are pollutant names 
                               (e.g., 'pm2_5') and values are their calculated 
                               AQI sub-index scores.
                               
    Returns:
        str: The relative path to the generated graph image (e.g., 'static/graph.png').
    """
    # Filter out pollutants with no data (sub-index of 0)
    valid_pollutants = {p: v for p, v in sub_index_data.items() if v > 0}
    
    if not valid_pollutants:
        # If no data, we can't generate a graph. Return None.
        return None

    pollutants = list(valid_pollutants.keys())
    values = list(valid_pollutants.values())

    plt.figure(figsize=(12, 7))
    barplot = sns.barplot(x=pollutants, y=values, palette="viridis")
    
    # Add values on top of the bars
    for i, v in enumerate(values):
        barplot.text(i, v + 1, str(v), color='white', ha="center")

    plt.title(f"AQI Sub-Index for Each Pollutant at {station_name}", fontsize=16, color='white')
    plt.ylabel("AQI Sub-Index Value", fontsize=12, color='white')
    plt.xlabel("Pollutant", fontsize=12, color='white')
    
    # Customize plot appearance for a dark theme
    fig = plt.gcf()
    fig.patch.set_facecolor('#383838')
    ax = plt.gca()
    ax.set_facecolor('#2c2c2c')
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white') 
    ax.spines['right'].set_color('white')
    ax.spines['left'].set_color('white')

    # Ensure the static directory exists
    static_dir = 'static'
    if not os.path.exists(static_dir):
        os.makedirs(static_dir)
        
    # Generate a unique filename to avoid browser caching issues
    filename = f"aqi_graph_{uuid.uuid4().hex}.png"
    filepath = os.path.join(static_dir, filename)
    
    plt.tight_layout()
    plt.savefig(filepath, facecolor=fig.get_facecolor())
    plt.close()
    
    return filepath
