import pandas as pd
import numpy as np

np.random.seed(42)
n = 3000

# ── Input Features ──────────────────────────────────────────────
soil_types   = ['Sandy', 'Loamy', 'Clay', 'Silt', 'Peaty']
crop_types   = ['Wheat', 'Rice', 'Maize', 'Sugarcane',
                'Cotton', 'Soybean', 'Groundnut', 'Barley']
fertilizers  = ['Urea', 'DAP', 'MOP', 'NPK', 'Ammonium Sulphate',
                'SSP', 'Compost', '14-35-14']

soil  = np.random.choice(soil_types,  n)
crop  = np.random.choice(crop_types,  n)
temp  = np.round(np.random.uniform(15, 45, n), 1)   # °C
humid = np.round(np.random.uniform(20, 100, n), 1)  # %
moist = np.round(np.random.uniform(10, 60, n), 1)   # %
N     = np.random.randint(0,  140, n)               # kg/ha
P     = np.random.randint(0,  140, n)
K     = np.random.randint(0,  200, n)
pH    = np.round(np.random.uniform(4.5, 8.5, n), 1)
rain  = np.round(np.random.uniform(50, 300, n), 1)  # mm

# ── Rule-based Fertilizer Label ──────────────────────────────────
def assign_fertilizer(row):
    s, c = row['Soil_Type'], row['Crop_Type']
    n_val, p_val, k_val = row['Nitrogen'], row['Phosphorus'], row['Potassium']
    ph = row['pH']

    # Very low N → Urea (pure nitrogen source)
    if n_val < 30:
        return 'Urea'

    # Low P → DAP (high phosphorus)
    if p_val < 25:
        return 'DAP'

    # Low K → MOP (potassium)
    if k_val < 40:
        return 'MOP'

    # Acidic soil → Ammonium Sulphate
    if ph < 5.5:
        return 'Ammonium Sulphate'

    # Peaty / Silt soil → Compost
    if s in ['Peaty', 'Silt']:
        return 'Compost'

    # Sandy soil + cereal crops → NPK
    if s == 'Sandy' and c in ['Wheat', 'Barley', 'Maize']:
        return 'NPK'

    # Rice or Sugarcane on Clay/Loamy → SSP
    if c in ['Rice', 'Sugarcane'] and s in ['Clay', 'Loamy']:
        return 'SSP'

    # Cotton / Soybean / Groundnut → 14-35-14
    if c in ['Cotton', 'Soybean', 'Groundnut']:
        return '14-35-14'

    # Balanced nutrients → NPK as default
    return 'NPK'

# ── Build DataFrame ───────────────────────────────────────────────
df = pd.DataFrame({
    'Soil_Type'   : soil,
    'Crop_Type'   : crop,
    'Temperature' : temp,
    'Humidity'    : humid,
    'Moisture'    : moist,
    'Nitrogen'    : N,
    'Phosphorus'  : P,
    'Potassium'   : K,
    'pH'          : pH,
    'Rainfall'    : rain,
})

df['Fertilizer'] = df.apply(assign_fertilizer, axis=1)

# ── Save ──────────────────────────────────────────────────────────
df.to_csv('fertilizer_dataset.csv', index=False)

print("✅ Dataset generated successfully!")
print(f"   Shape  : {df.shape}")
print(f"   Columns: {list(df.columns)}")
print("\nFertilizer distribution:")
print(df['Fertilizer'].value_counts())