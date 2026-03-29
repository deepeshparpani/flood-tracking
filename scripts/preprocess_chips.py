import os
import glob
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
import geopandas as gpd
from shapely.geometry import box
import torch

def reproject_and_resample(src_path, dst_crs, resampling_method, target_resolution=None):
    """
    Reads a raster, reprojects it to dst_crs, and resamples to target_resolution.
    Returns the reprojected array and its metadata.
    """
    with rasterio.open(src_path) as src:
        # Calculate transform and dimensions for the target CRS
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=target_resolution
        )
        kwargs = src.meta.copy()
        kwargs.update({
            'crs': dst_crs,
            'transform': transform,
            'width': width,
            'height': height
        })

        dst_array = np.zeros((src.count, height, width), dtype=np.float32)

        for i in range(1, src.count + 1):
            reproject(
                source=rasterio.band(src, i),
                destination=dst_array[i-1],
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=dst_crs,
                resampling=resampling_method
            )
        return dst_array, kwargs

def normalize_sar(sar_array):
    # SAR Backscatter: Clip -25 to 0 dB, normalize to [0, 1]
    sar_clipped = np.clip(sar_array, -25.0, 0.0)
    sar_norm = (sar_clipped - (-25.0)) / 25.0
    return sar_norm

def normalize_s2(s2_array):
    # Sentinel-2: Divide 10,000-scale reflectance by 10000.0 and clamp to [0, 1]
    s2_norm = np.clip(s2_array / 10000.0, 0.0, 1.0)
    return s2_norm

def normalize_pop(pop_array):
    # Population: log scale log(1 + pop) handling extreme urban density spikes
    return np.log1p(np.maximum(pop_array, 0))

def process_region(region_id, region_paths, output_dir, split="train", chip_size=224, nodata_val=-9999.0):
    # Default CRS and ~10m resolution in EPSG:4326 (approx 0.00009 degrees)
    target_crs = 'EPSG:4326'
    res_deg = 0.00009 
    
    print(f"[{split.upper()}] Processing region: {region_id}...")
    
    # 1. CRS Alignment & Resolution Resampling
    # Bilinear for features
    sar_arr, _ = reproject_and_resample(region_paths['sar'], target_crs, Resampling.bilinear, res_deg)
    s2_arr, _ = reproject_and_resample(region_paths['s2'], target_crs, Resampling.bilinear, res_deg)
    insar_arr, _ = reproject_and_resample(region_paths['insar'], target_crs, Resampling.bilinear, res_deg)
    # Nearest neighbor for categorical/discrete layers (masks, population)
    mask_arr, _ = reproject_and_resample(region_paths['mask'], target_crs, Resampling.nearest, res_deg)
    pop_arr, _ = reproject_and_resample(region_paths['pop'], target_crs, Resampling.nearest, res_deg)
    
    # Force arrays to precisely the same dimensions by cropping to the minimum span 
    # (handles microscopic raster bounding box discrepancies)
    min_h = min(sar_arr.shape[1], s2_arr.shape[1], insar_arr.shape[1], mask_arr.shape[1], pop_arr.shape[1])
    min_w = min(sar_arr.shape[2], s2_arr.shape[2], insar_arr.shape[2], mask_arr.shape[2], pop_arr.shape[2])
    
    sar_arr = sar_arr[:, :min_h, :min_w]
    s2_arr = s2_arr[:, :min_h, :min_w]
    insar_arr = insar_arr[:, :min_h, :min_w]
    mask_arr = mask_arr[:, :min_h, :min_w]
    pop_arr = pop_arr[:, :min_h, :min_w]

    # 2. Normalization Flow
    sar_norm = normalize_sar(sar_arr)
    s2_norm = normalize_s2(s2_arr)
    pop_norm = normalize_pop(pop_arr)
    insar_norm = np.clip(insar_arr, 0.0, 1.0) # Standard 0 to 1 mapping
    
    # Stack features (e.g. S1 VV/VH = 2, S2 RGB/NIR/SWIR = 5, InSAR = 1)
    features = np.concatenate([sar_norm, s2_norm, insar_norm], axis=0)
    
    # Handle masks: collapse multi-band if erroneously loaded
    mask = mask_arr[0]
    pop = pop_norm[0]
    
    out_path = os.path.join(output_dir, split)
    os.makedirs(out_path, exist_ok=True)
    
    # 3. Chip Generation (Sliding Window)
    chip_idx = 0
    saved_count = 0
    
    for y in range(0, min_h - chip_size + 1, chip_size):
        for x in range(0, min_w - chip_size + 1, chip_size):
            mask_chip = mask[y:y+chip_size, x:x+chip_size]
            
            # Filtering criteria: Discard entirely nodata/clouds
            if np.all(mask_chip == nodata_val):
                continue
                
            features_chip = features[:, y:y+chip_size, x:x+chip_size]
            pop_chip = pop[y:y+chip_size, x:x+chip_size]
            
            # Pack PyTorch Serialized format
            data_dict = {
                "features": torch.from_numpy(features_chip).float(),
                "mask": torch.from_numpy(mask_chip).long(),
                "pop_weight": torch.from_numpy(pop_chip).float()
            }
            
            save_name = f"{region_id}_{chip_idx}.pt"
            torch.save(data_dict, os.path.join(out_path, save_name))
            
            chip_idx += 1
            saved_count += 1
            
    print(f"Generated {saved_count} chips for region {region_id}")

def main():
    target_output_dir = "data/processed"
    os.makedirs(target_output_dir, exist_ok=True)
    
    # Placeholder mapping your raw TIFF files per region/scene
    # This dictionary maps an ID to the 5 exact mandatory files
    raw_data_registry = {
    "s1_dir": "./data/raw/urbansar/urban_sar_floods/s1_grd",
    "s2_dir": "./data/raw/urbansar/urban_sar_floods/s2_l2a",
    "coherence_dir": "./data/raw/urbansar/urban_sar_floods/coherence",
    "mask_dir": "./data/raw/urbansar/urban_sar_floods/mask", # Note: if it fails again, check if this is 'mask' instead of 'masks'
    "pop_dir": "./data/raw/worldpop",
    "output_train": "./data/processed/train",
    "output_val": "./data/processed/val"
}
    
    
    if not raw_data_registry:
        print("Preprocessing definitions mapped successfully. Populate `raw_data_registry` to execute extraction.")
        
   # 1. Dynamically find all unique regions (e.g., "Houston", "Beira") by looking at the mask files
    mask_dir = raw_data_registry["mask_dir"]
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.tif')]
    
    # UrbanSARFloods prefixes files with the region name (e.g., "Houston_mask.tif")
    # This grabs the prefix before the first underscore
    region_ids = list(set([f.split('_')[0] for f in mask_files]))
    print(f"Found {len(region_ids)} unique regions to process: {region_ids}")

    # 2. Loop through the discovered regions
    for i, region_id in enumerate(region_ids):
        # Simple 80/20 train/val split based on the region index
        split = "val" if i % 5 == 0 else "train"
        target_output_dir = raw_data_registry[f"output_{split}"]
        
        print(f"--- Processing {region_id} into {split} set ---")
        
        process_region(
            region_id=region_id,
            region_paths=raw_data_registry,  # Pass the directory dictionary
            output_dir=target_output_dir,
            split=split
        )

if __name__ == "__main__":
    main()
