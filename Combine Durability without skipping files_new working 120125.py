# -*- coding: utf-8 -*-
"""
Cleaned and modular version of your DTA/EIS aggregation script.
- Missing Vf1/Vf2/HFR/Zimag -> filled with 0
- Robust parsing and consistent column names
- Writes combined.xlsx and a 1hr summary
- Saves combined plot (png/pdf)

Author: tpham + ChatGPT (clean refactor)
Date: 2025-12-01 (script refactor)
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import linregress

# === CONFIG ===
data_folder = r"Y:\5900\HydrogenTechFuelCellsGroup\CO2R\Nhan P\Experiments\CO2 Cell Testing\TS2\2NP53_Break in at 0p3slpm\Durability at 400 mA"
cell_area_cm2 = 25  # update if different
font_size = 16
RE = 0  # reference offset (e.g., 0 for RHE)

# === HELPERS ===
def safe_get(series_or_df, key, default=0):
    """
    Return series_or_df[key] if exists; otherwise returns default or a series/array of default.
    If series_or_df is a DataFrame and key missing, returns a numpy array filled with default of same length.
    """
    if series_or_df is None:
        return default
    if isinstance(series_or_df, pd.DataFrame):
        if key in series_or_df.columns:
            return series_or_df[key]
        else:
            # return a Series of default values with same index length
            return pd.Series([default] * len(series_or_df), index=series_or_df.index)
    else:
        # series_or_df is a Series-like object
        try:
            return series_or_df.get(key, default)
        except Exception:
            return default

def log_missing_columns(filepath, required_cols, df_cols):
    missing = [c for c in required_cols if c not in df_cols]
    if missing:
        print(f"[WARN] {os.path.basename(filepath)} - missing columns: {missing}")
    return missing

# === PARSERS ===
def parse_dta_file(filepath):
    """
    Parse a GSTATIC-like .DTA file that contains a CURVE/TABLE block.
    Returns (df, headers) or (None, None) on parse error.
    """
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()

        curve_start = None
        n_points = None
        for i, line in enumerate(lines):
            if line.startswith("CURVE") or line.startswith("GALVANOSTATIC"):
                parts = line.strip().split('\t')
                if len(parts) >= 3 and parts[1].upper() == "TABLE":
                    try:
                        n_points = int(parts[2])
                        curve_start = i
                        break
                    except Exception:
                        continue

        if curve_start is None:
            print(f"[ERROR] 'CURVE' table not found in {filepath}")
            return None, None

        header_line = lines[curve_start + 1].strip()
        headers = header_line.split('\t')
        data_start_idx = curve_start + 3
        data_lines = lines[data_start_idx:data_start_idx + n_points]
        data = [line.strip().split('\t') for line in data_lines]
        df = pd.DataFrame(data, columns=headers)

        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        return df, headers

    except Exception as e:
        print(f"[ERROR] parse_dta_file {filepath}: {e}")
        return None, None


def parse_pwrgalveismon(filepath):
    """
    Parse PWRGALVEISMON-like .DTA with a ZCURVE block or a simple Time/Vdc/Idc table.
    Returns DataFrame or None.
    """
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()

        # Find the start of the table: either a 'ZCURVE' or a line that contains Time and Vdc headers
        data_start = None
        header_line = None
        for i, line in enumerate(lines):
            if line.strip().upper().startswith('ZCURVE'):
                data_start = i
                header_line = lines[i + 1].strip()
                break
            # sometimes header occurs in other ways; try to detect the header row
            if all(tok in line for tok in ['Time', 'Vdc', 'Idc']):
                data_start = i
                header_line = lines[i].strip()
                break

        if data_start is None or header_line is None:
            print(f"[ERROR] 'ZCURVE' / expected header not found in {filepath}")
            return None

        header_cols = header_line.split('\t')
        # Data often starts 2 lines after header (one blank + data), but we'll be generous
        data_lines = lines[data_start + 2:]
        data = [line.strip().split('\t') for line in data_lines if line.strip()]
        if not data:
            print(f"[ERROR] No data rows parsed in {filepath}")
            return None

        df = pd.DataFrame(data, columns=header_cols[:len(data[0])])
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        return df

    except Exception as e:
        print(f"[ERROR] parse_pwrgalveismon {filepath}: {e}")
        return None

# === PROCESSORS ===
def process_gstatic(filepath):
    """
    Process GSTATIC-type file. Missing columns are filled with 0.
    Returns DataFrame with columns:
      ['Time (s)', 'Current Density (mA/cm²)', 'Potential (V)', 'Anode vs RHE (V)', 'Cathode vs RHE (V)', 'HFR (Ωcm2)', 'Source File']
    """
    df, headers = parse_dta_file(filepath)
    if df is None:
        return None

    # Required/optional columns that we try to use
    required = ['T', 'Im', 'Vf', 'Vf1', 'Vf2']
    missing = log_missing_columns(filepath, required, df.columns)

    out = pd.DataFrame(index=df.index)
    out['Time (s)'] = safe_get(df, 'T', 0)
    out['Current Density (mA/cm²)'] = -safe_get(df, 'Im', 0) / cell_area_cm2 * 1000
    out['Potential (V)'] = -safe_get(df, 'Vf', 0)

    # Half-cell potentials: if missing they'll be zeros
    out['Anode vs RHE (V)'] = safe_get(df, 'Vf1', 0) - RE
    out['Cathode vs RHE (V)'] = np.abs(safe_get(df, 'Vf2', 0) - RE)

    # GSTATIC normally won't have HFR; use 0
    out['HFR (Ωcm2)'] = 0.0
    out['Zimag'] = 0.0

    out['Source File'] = os.path.basename(filepath)
    return out.reset_index(drop=True)


def process_eismon(filepath):
    """
    Process PWRGALVEISMON main file and optionally merge AECH1/AECH2 files.
    Missing Zreal/Zimag/AE files are filled with zeros.
    Returns DataFrame with columns similar to process_gstatic but with HFR possibly populated.
    """
    df = parse_pwrgalveismon(filepath)
    if df is None:
        return None

    out = pd.DataFrame(index=df.index)
    # Try different time labels
    time_series = safe_get(df, 'Time', None)
    if isinstance(time_series, pd.Series) and not time_series.isnull().all():
        out['Time (s)'] = time_series
    else:
        # Fallback to 'T' or zeros
        out['Time (s)'] = safe_get(df, 'T', 0)

    out['Potential (V)'] = -safe_get(df, 'Vdc', 0)
    out['Current Density (mA/cm²)'] = -safe_get(df, 'Idc', 0) / cell_area_cm2 * 1000

    # HFR (Zreal) and Zimag
    out['HFR (Ωcm2)'] = safe_get(df, 'Zreal', 0) * cell_area_cm2
    out['Zimag'] = safe_get(df, 'Zimag', 0)

    out['Source File'] = os.path.basename(filepath)

    # Merge AECH1 and AECH2 if available, otherwise fill zeros
    # Use merge_asof to align nearest times
    def try_merge_aech(out_df, suffix, filename_suffix):
        aech_file = Path(filepath).with_suffix('').with_name(Path(filepath).stem + filename_suffix).with_suffix('.DTA')
        # The above is a bit conservative; simpler alternative:
        aech_file = str(Path(filepath).with_suffix('').parent / (Path(filepath).stem + filename_suffix + ".DTA"))

        if os.path.exists(aech_file):
            aech_df = parse_pwrgalveismon(aech_file)
            if aech_df is not None and 'Time' in aech_df.columns and 'Vdc' in aech_df.columns:
                tmp = aech_df[['Time', 'Vdc']].rename(columns={'Vdc': suffix})
                tmp[suffix] = tmp[suffix] - RE
                merged = pd.merge_asof(
                    out_df.sort_values("Time (s)").reset_index(drop=True),
                    tmp.rename(columns={'Time': 'Time (s)'}).sort_values("Time (s)"),
                    on="Time (s)", direction="nearest"
                )
                return merged
            else:
                # add column of zeros
                out_df[suffix] = 0.0
                return out_df
        else:
            out_df[suffix] = 0.0
            return out_df

    # Anode (AECH1)
    out = try_merge_aech(out, 'Anode vs RHE (V)', "_AECH1")
    # Cathode (AECH2)
    out = try_merge_aech(out, 'Cathode vs RHE (V)', "_AECH2")

    # ensure absolute for cathode like you had before
    if 'Cathode vs RHE (V)' in out.columns:
        out['Cathode vs RHE (V)'] = np.abs(out['Cathode vs RHE (V)'])

    # Fill NaNs introduced by merges with 0
    out = out.fillna(0)

    return out.reset_index(drop=True)

# === PLOTTING & AGGREGATION ===
def plot_data(df, output_path, title="Potential and HFR vs Time"):
    if df is None or df.empty:
        print("[WARN] plot_data received empty DataFrame.")
        return np.nan, np.nan

    df = df.copy()

    # Ensure Time (s) exists
    if 'Time (s)' not in df.columns:
        if 'End Time (min)' in df.columns:
            df['Time (s)'] = df['End Time (min)'] * 60
        else:
            raise KeyError("DataFrame must contain 'Time (s)' or 'End Time (min)' for plotting.")

    # Create figure
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.set_xlabel("Time (h)", fontsize=font_size)
    ax1.set_ylabel("Potential (V)", fontsize=font_size)
    ax1.plot(df['Time (s)'] / 3600, df['Potential (V)'], marker='o', linestyle='none', markersize=4, label='Potential (V)')
    # Keep your earlier y-limits if desired; otherwise comment out
    try:
        ax1.set_ylim(2.1, 5.6)
        ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
        ax1.yaxis.set_minor_locator(ticker.AutoMinorLocator(1))
    except Exception:
        pass
    ax1.tick_params(axis='y', labelsize=font_size)
    ax1.tick_params(axis='x', labelsize=font_size)

    # HFR axis if nonzero values present
    has_hfr = 'HFR (Ωcm2)' in df.columns and (df['HFR (Ωcm2)'] != 0).any()
    slope_hfr = np.nan
    if has_hfr:
        ax2 = ax1.twinx()
        ax2.set_ylabel("HFR (Ω cm2)", fontsize=font_size)
        ax2.plot(df['Time (s)'] / 3600, df['HFR (Ωcm2)'], marker='o', linestyle='none', markerfacecolor='white', markeredgecolor='purple', label='HFR (Ωcm2)')
        ax2.set_ylim(bottom=0)
        ax2.tick_params(axis='y', labelsize=font_size)
    else:
        ax2 = None

    # Compute slopes (use all values including zeros; drop NaNs)
    slope_pot = np.nan
    valid_pot = df[['Time (s)', 'Potential (V)']].dropna()
    if len(valid_pot) > 1:
        slope_pot, _, _, _, _ = linregress(valid_pot['Time (s)'] / 3600, valid_pot['Potential (V)'])

    if has_hfr:
        valid_hfr = df[['Time (s)', 'HFR (Ωcm2)']].dropna()
        if len(valid_hfr) > 1:
            slope_hfr, _, _, _, _ = linregress(valid_hfr['Time (s)'] / 3600, valid_hfr['HFR (Ωcm2)'])

    # Annotations
    text_x = 0.95 * max(df['Time (s)'] / 3600)
    y_pot_text = 2.15
    ax1.text(text_x, y_pot_text, f"Potential decay: {1000 * slope_pot:.3f} mV/hr", fontsize=font_size, ha='right', va='bottom')

    if has_hfr and ax2 is not None:
        y_hfr_text = ax2.get_ylim()[1] * 0.85 if ax2.get_ylim()[1] > 0 else 1
        ax2.text(text_x, y_hfr_text, f"HFR decay: {slope_hfr:.3f} mΩ/hr", fontsize=font_size, ha='right', va='bottom')

    plt.title(title, fontsize=font_size)
    ax1.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.tight_layout()

    # Save
    png_path = Path(output_path)
    pdf_path = png_path.with_suffix('.pdf')
    plt.savefig(png_path)
    plt.savefig(pdf_path)
    plt.close()

    return slope_pot, slope_hfr


def aggregate_every_1_hours(df):
    """
    Create summary rows for each hour (averaging last 5 minutes of each hour).
    Returns DataFrame with stats per hour.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    combined_df = df.copy()
    combined_df['Time (min)'] = combined_df['Time (s)'] / 60
    max_time_min = combined_df['Time (min)'].max()
    if pd.isna(max_time_min):
        return pd.DataFrame()

    num_hours = int(max_time_min // 60)
    summary_list = []
    for i in range(1, num_hours + 1):
        end_time = i * 60
        start_time = end_time - 5  # last 5 minutes
        mask = (combined_df['Time (min)'] >= start_time) & (combined_df['Time (min)'] <= end_time)
        slice_df = combined_df.loc[mask]
        if slice_df.empty:
            continue
        row = {
            'Hour': i,
            'Start Time (min)': start_time,
            'End Time (min)': end_time,
            'Avg Potential (V)': slice_df['Potential (V)'].mean(),
            'Std Potential (V)': slice_df['Potential (V)'].std(),
            'Avg Anode Potential (V)': slice_df.get('Anode vs RHE (V)', pd.Series([0])).mean(),
            'Std Anode Potential (V)': slice_df.get('Anode vs RHE (V)', pd.Series([0])).std(),
            'Avg Cathode Potential (V)': slice_df.get('Cathode vs RHE (V)', pd.Series([0])).mean(),
            'Std Cathode Potential (V)': slice_df.get('Cathode vs RHE (V)', pd.Series([0])).std(),
            'Avg Current Density (mA/cm²)': slice_df['Current Density (mA/cm²)'].mean(),
            'Std Current Density (mA/cm²)': slice_df['Current Density (mA/cm²)'].std(),
            'Avg HFR (Ωcm2)': slice_df.get('HFR (Ωcm2)', pd.Series([0])).mean(),
            'Std HFR (Ωcm2)': slice_df.get('HFR (Ωcm2)', pd.Series([0])).std(),
            'Avg Zimag': slice_df.get('Zimag', pd.Series([0])).mean(),
            'Std Zimag': slice_df.get('Zimag', pd.Series([0])).std(),
        }
        summary_list.append(row)

    return pd.DataFrame(summary_list)

# === MAIN ===
def main(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Data folder not found: {folder}")

    all_files = sorted([p for p in folder.iterdir() if p.suffix.upper() == '.DTA'], key=lambda x: x.stat().st_mtime)
    print("Files found for processing:")
    for f in all_files:
        print(f"  {f.name} - Modified: {datetime.fromtimestamp(f.stat().st_mtime)}")

    combined_df = pd.DataFrame()
    current_time_offset = 0
    success_count = 0
    fail_count = 0

    for filepath in all_files:
        filename = filepath.name
        filename_upper = filename.upper()

        if filename_upper.startswith("PWRGSTATIC"):
            df = process_gstatic(str(filepath))
        elif filename_upper.startswith("PWRGALVEISMON"):
            df = process_eismon(str(filepath))
        else:
            print(f"Skipping unknown file: {filename}")
            continue

        if df is None or df.empty:
            print(f"Skipping file due to parse error or no data: {filename}")
            fail_count += 1
            continue

        if 'Time (s)' not in df.columns:
            print(f"[ERROR] 'Time (s)' column missing in file: {filename}. Available: {df.columns.tolist()}")
            fail_count += 1
            continue

        print(f"Processed {filename} -> Columns: {df.columns.tolist()} | Rows: {len(df)}")

        # compact: ensure Time (s) numeric
        df['Time (s)'] = pd.to_numeric(df['Time (s)'], errors='coerce').fillna(0)

        # Adjust time offset to avoid overlap
        df['Time (s)'] += current_time_offset
        if df['Time (s)'].iloc[0] == current_time_offset:
            df.loc[df.index[0], 'Time (s)'] += 1
        current_time_offset = df['Time (s)'].iloc[-1]

        combined_df = pd.concat([combined_df, df], ignore_index=True)
        success_count += 1

    print(f"Processed files: success={success_count}, failed={fail_count}")

    # Output folder
    output_folder = folder / "combined_output"
    output_folder.mkdir(parents=True, exist_ok=True)

    # Split-and-save helper
    def split_and_save_excel(df_to_save, writer, sheet_base="Full Timeline", max_rows=1048576):
        n_rows = len(df_to_save)
        if n_rows <= max_rows:
            df_to_save.to_excel(writer, sheet_name=sheet_base, index=False)
        else:
            num_parts = (n_rows // max_rows) + 1
            for i in range(num_parts):
                start_row = i * max_rows
                end_row = min((i + 1) * max_rows, n_rows)
                df_part = df_to_save.iloc[start_row:end_row]
                sheet_name = f"{sheet_base}_part{i+1}"
                df_part.to_excel(writer, sheet_name=sheet_name, index=False)
                print(f"  -> Wrote rows {start_row}–{end_row} into {sheet_name}")

    combined_excel_path = output_folder / "combined.xlsx"
    with pd.ExcelWriter(combined_excel_path) as writer:
        split_and_save_excel(combined_df, writer, sheet_base="Full Timeline")
        summary_df = aggregate_every_1_hours(combined_df)
        summary_df.to_excel(writer, sheet_name="1hr Avg Summary", index=False)

    print(f"Combined data exported to: {combined_excel_path}")

    # Plot
    plot_full_png = output_folder / "combined_plot_full.png"
    slope_pot_full, slope_hfr_full = plot_data(combined_df, str(plot_full_png), title="Combined Data: Potential and HFR vs Time")

    print(f"Full data plot saved: {plot_full_png} (V decay={slope_pot_full:.6f} V/hr, HFR decay={slope_hfr_full:.6f} mOhm/hr)")

    return combined_df, summary_df

if __name__ == "__main__":
    # Change data_folder above or pass here
    combined_df, summary_df = main(data_folder)
