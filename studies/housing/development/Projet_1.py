import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import geoplot as gplt
import pyproj

import os
import contextily as ctx

#import geopandas.crs as gcrs

# defining a simple plot function, input list containing features of names found in dataframe
def plotTwo(df,lst):
    
    # load california from module, common for all plots
    cali = gpd.read_file(gplt.datasets.get_path('california_congressional_districts'))
    cali = cali.to_crs(epsg=3857) 
    cali = cali.assign(area=cali.geometry.area)
    
    
    # Create a geopandas geometry feature; input dataframe should contain .longtitude, .latitude
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326")

   # gdf = gpd.GeoDataFrame(df,geometry=gpd.points_from_xy(df.longitude,df.latitude))
    proj = pyproj.CRS.from_proj4("+proj=aea +lat_1=34 +lat_2=40.5 +lat_0=37.25 +lon_0=-119 +datum=WGS84 +units=m +no_defs")

    # Transformer les coordonnées du GeoDataFrame vers la nouvelle projection
    gdf = gdf.to_crs(proj)
    ii=-1
    fig,ax = plt.subplots(1,2,figsize=(21,6),subplot_kw={'projection': proj})
    for i in lst:

        ii+=1
        tgdf = gdf.sort_values(by=i,ascending=True) 
        gplt.polyplot(cali,projection=proj,ax=ax[ii]) # the module already has california 
        gplt.pointplot(tgdf,ax=ax[ii],hue=i,cmap='plasma',legend=True,alpha=1.0,s=3) # 
        ax[ii].set_title(i)

    plt.tight_layout()
    plt.subplots_adjust(wspace=-0.5)


df = pd.read_csv("Data/housing.csv")
pd.set_option("display.max_columns",None)
print(df.head())
print(df.info())


####### À propos de ce fichier
"""
Proposer des modifications
1. longitude : mesure de la distance à l'ouest d'une maison ; une valeur plus élevée indique une distance plus à l'ouest
2. latitude : mesure de la distance au nord d'une maison ; une valeur plus élevée indique une distance au nord
3. housingMedianAge : âge médian d'une maison dans un bloc ; un nombre inférieur indique un bâtiment plus récent
4. totalRooms : nombre total de pièces dans un bloc
5. totalBedrooms : nombre total de chambres dans un bloc
6. population : nombre total de personnes résidant dans un bloc
7. households : nombre total de ménages, un groupe de personnes résidant dans une unité d'habitation, pour un bloc
8. medianIncome : revenu médian des ménages dans un bloc de maisons (mesuré en dizaines de milliers de dollars américains)
9. medianHouseValue : valeur médiane des maisons pour les ménages dans un bloc (mesurée en dollars américains)
10. oceanProximity : emplacement de la maison par rapport à l'océan/la mer

"""
# on regarde les colonnes vides
df[df.isna().any(axis=1)]
df = df.drop("ocean_proximity",axis = 1)
df_train, df_test = train_test_split(df, test_size = 0.3, random_state = 43)
print(df_train.head())
corrMat = df_train.corr()
sns.heatmap(corrMat, annot= True, cmap='coolwarm',fmt='.2f')
plt.show()

plotTwo(df_train,['population','median_income'])



# Définir le chemin de la base de données PROJ
# os.environ['PROJ_LIB'] = '/usr/share/proj'  # Remplacez par le chemin correct sur votre système


#df = pd.read_csv('data/housing.csv')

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