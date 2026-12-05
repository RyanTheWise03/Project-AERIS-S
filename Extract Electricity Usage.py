import os
import pandas as pd
import numpy as np
from google.colab import drive

drive.mount('/content/drive')
base_dir = '/content/drive/MyDrive/REFIT'

# نگاشت اولیه طبق فایل راهنمای CLEAN_READ_ME_081116.txt
SHIFTABLE_MAP = {
    'CLEAN_House1.csv':  ['Appliance5', 'Appliance6'],  # لباسشویی Beko + ظرفشویی Bosch
    'CLEAN_House2.csv':  ['Appliance2', 'Appliance3'],  # لباسشویی LG + ظرفشویی
    'CLEAN_House3.csv':  ['Appliance5', 'Appliance6'],  # ظرفشویی Bosch + لباسشویی
    'CLEAN_House4.csv':  ['Appliance4', 'Appliance5'],  # لباسشویی ۱ + لباسشویی ۲
    'CLEAN_House5.csv':  ['Appliance3', 'Appliance4'],  # لباسشویی AEG + ظرفشویی
    'CLEAN_House11.csv': ['Appliance3', 'Appliance4'],  # لباسشویی + ظرفشویی
}

for filename, shift_cols in SHIFTABLE_MAP.items():
    input_path = os.path.join(base_dir, filename)
    if not os.path.exists(input_path):
        print(f"فایل {filename} یافت نشد.")
        continue

    out_name = filename.replace('CLEAN_', 'hourly_')
    output_path = os.path.join(base_dir, out_name)

    print(f"\n==========================================")
    print(f"در حال پردازش {filename} ...")
    df = pd.read_csv(input_path)

    # 1. اعمال فیلتر رسمی Issues == 0 طبق فایل راهنما
    if 'Issues' in df.columns:
        df = df[df['Issues'] == 0]

    # 2. هم‌ترازی زمانی
    df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
    df = df.dropna(subset=['Time']).sort_values('Time')
    df = df.drop_duplicates(subset=['Time'], keep='first').set_index('Time')

    # 3. پاک‌سازی مقادیر غیرعادی
    power_cols = [c for c in df.columns if c == 'Aggregate' or c.startswith('Appliance')]
    for col in power_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df.loc[(df[col] < 0) | (df[col] > 15000), col] = np.nan

    # 4. تجمیع ساعتی
    hourly_df = df[power_cols].resample('1h').mean()
    hourly_df = hourly_df.interpolate(method='linear', limit=2).dropna()

    # 5. بررسی سلامت دستگاه‌های جابه‌جاپذیر منتخب در این خانه
    valid_shift = [c for c in shift_cols if c in hourly_df.columns]
    for c in valid_shift:
        active_h = (hourly_df[c] > 10).sum()
        print(f"  -> {c}: میانگین={hourly_df[c].mean():.1f}W | بیشینه={hourly_df[c].max():.1f}W | ساعات فعال={active_h}")

    # 6. محاسبه بار جابه‌جاپذیر و بار پایه باقیمانده
    hourly_df['Shiftable_Total_W'] = hourly_df[valid_shift].sum(axis=1)
    hourly_df['BaseLoad_W'] = (hourly_df['Aggregate'] - hourly_df['Shiftable_Total_W']).clip(lower=0)

    hourly_df.to_csv(output_path)
    print(f"ذخیره شد: {out_name} | کل ساعت‌ها: {len(hourly_df)} | میانگین بار پایه: {hourly_df['BaseLoad_W'].mean():.1f} W")