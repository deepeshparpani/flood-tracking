import os
import glob
import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np

# Paths
base_dir = "./data/raw/urbansar/urban_sar_floods"
pop_dir = "./data/raw/worldpop"

# Map the cities in the dataset to the WorldPop files you downloaded
# (Assuming your 1km USA file is named something like 'usa_ppp_2020_1km.tif')
city_to_pop = {
    "Houston": "usa_pop_2020_CN_1km_R2025A_UA_v1.tif", 
    "Lumberton": "usa_pop_2020_CN_1km_R2025A_UA_v1.tif"
    # Add other countries here later (e.g., "Beira": "moz_ppp_2020.tif")
}

def create_pop_chips():
    # We will just test with the Flooded Urban (03_FU) folder for now
    sar_folder = os.path.join(base_dir, "03_FU", "SAR")
    pop_out_folder = os.path.join(base_dir, "03_FU", "POP")
    os.makedirs(pop_out_folder, exist_ok=True)

    sar_files = glob.glob(os.path.join(sar_folder, "*_SAR.tif"))
    print(f"Found {len(sar_files)} SAR chips in 03_FU. Generating POP chips...")

    for sar_path in sar_files:
        filename = os.path.basename(sar_path)
        city_name = filename.split('_')[1]
        
        # Skip cities we don't have pop data for yet
        if city_name not in city_to_pop:
            continue

        pop_file = os.path.join(pop_dir, city_to_pop[city_name])
        if not os.path.exists(pop_file):
            print(f"Missing {pop_file} for {city_name}!")
            continue

        pop_out_path = os.path.join(pop_out_folder, filename.replace("_SAR.tif", "_POP.tif"))
        
        # Open the target SAR chip to get its exact shape, CRS, and geographical transform
        with rasterio.open(sar_path) as src_sar:
            kwargs = src_sar.meta.copy()
            kwargs.update({
                'count': 1,
                'dtype': 'float32',
                'nodata': 0
            })

            # Open the massive WorldPop file and resample/crop it directly into the SAR grid
            with rasterio.open(pop_file) as src_pop:
                pop_array = np.zeros((1, src_sar.height, src_sar.width), dtype=np.float32)
                
                reproject(
                    source=rasterio.band(src_pop, 1),
                    destination=pop_array,
                    src_transform=src_pop.transform,
                    src_crs=src_pop.crs,
                    dst_transform=src_sar.transform,
                    dst_crs=src_sar.crs,
                    resampling=Resampling.nearest # Nearest neighbor to preserve population counts
                )

                # Save the new matched POP chip
                with rasterio.open(pop_out_path, 'w', **kwargs) as dst_pop:
                    dst_pop.write(pop_array)

    print("Finished generating POP chips!")

if __name__ == "__main__":
    create_pop_chips()