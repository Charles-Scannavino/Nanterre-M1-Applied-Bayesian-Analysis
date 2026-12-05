import os
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import contextily as ctx
import seaborn as sns

# Définir le chemin de la base de données PROJ
# os.environ['PROJ_LIB'] = '/usr/share/proj'  # Remplacez par le chemin correct sur votre système


df = pd.read_csv('data/housing.csv')

# Créer un GeoDataFrame à partir des coordonnées
gdf = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df.longitude, df.latitude),
    crs="EPSG:4326"  # Coordonnées géographiques en WGS84
)


# Charger le fichier de contours de pays de Natural Earth
usa = gpd.read_file('data/ne_110m_admin_1_states_provinces.shp')

# Filtrer pour obtenir uniquement la Californie
californie = usa[usa['name'] == 'California']

# Reprojecter la carte en EPSG:3857 pour correspondre aux tuiles de contextily
californie = californie.to_crs(epsg=3857)
gdf = gdf.to_crs(epsg=3857)

# Créer une palette de couleurs avec seaborn
cmap = sns.color_palette("viridis", as_cmap=True)

# Plot
fig, ax = plt.subplots(figsize=(10, 10))
californie.plot(ax=ax, color='white', edgecolor='black')

field_to_show = 'median_house_value'
field_to_show = 'median_income'
size_factor = 1
# Ajouter les points avec une évolution de la couleur et de la taille
scatter = ax.scatter(
    gdf.geometry.x, gdf.geometry.y,
    c=gdf[field_to_show], cmap='plasma',
    s=gdf[field_to_show] / size_factor, alpha=0.7, edgecolors='k', linewidths=0.5
)

# Ajouter une barre de couleur
cbar = plt.colorbar(scatter, ax=ax, orientation='vertical', pad=0.01)
cbar.set_label(field_to_show)

# Ajouter des tuiles de fond
ctx.add_basemap(ax, crs=gdf.crs.to_string())

plt.title(field_to_show +' en Californie')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.show()