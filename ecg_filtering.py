# filtering.py (VERSI MODULAR) #

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import (
    firwin,
    butter,
    cheby1,
    ellip,
    filtfilt,
    iirnotch
)

from scipy.stats import zscore

# PARAMETER DEFAULT #

FS = 200
# FS = 200

LOWCUT = 0.5
HIGHCUT = 40

FIR_ORDER = 21
IIR_ORDER = 4

# Parameter Notch Filter #
NOTCH_FREQ = 50
Q_FACTOR = 30

# NORMALISASI FREKUENSI #

nyquist = FS / 2

low = LOWCUT / nyquist
high = HIGHCUT / nyquist

# DESAIN FILTER FIR #

fir_hamming = firwin(
    FIR_ORDER,
    [LOWCUT, HIGHCUT],
    pass_zero=False,
    fs=FS,
    window='hamming'
)

fir_hann = firwin(
    FIR_ORDER,
    [LOWCUT, HIGHCUT],
    pass_zero=False,
    fs=FS,
    window='hann'
)

fir_blackman = firwin(
    FIR_ORDER,
    [LOWCUT, HIGHCUT],
    pass_zero=False,
    fs=FS,
    window='blackman'
)

# DESAIN FILTER IIR #

b_butter, a_butter = butter(
    IIR_ORDER,
    [low, high],
    btype='band'
)

b_cheby, a_cheby = cheby1(
    IIR_ORDER,
    1,
    [low, high],
    btype='band'
)

b_ellip, a_ellip = ellip(
    IIR_ORDER,
    1,
    40,
    [low, high],
    btype='band'
)

# DESAIN NOTCH FILTER #

if NOTCH_FREQ < nyquist:
    b_notch, a_notch = iirnotch(NOTCH_FREQ, Q_FACTOR, fs=FS)
    use_notch = True
else:
    use_notch = False

# FUNCTION SNR #

def calculate_snr(signal, noise):

    signal_power = np.mean(signal ** 2)

    noise_power = np.mean(noise ** 2)

    if noise_power == 0:
        return 0

    snr = 10 * np.log10(
        signal_power / noise_power
    )

    return snr

# FUNCTION FILTER ECG REALTIME #

def filter_ecg(ecg_signal):

    ecg_raw = np.array(
        ecg_signal,
        dtype=float
    )

    # NOTCH FILTERING (PRE-PROCESSING) #
    
    if use_notch:
        ecg = filtfilt(b_notch, a_notch, ecg_raw)
    else:
        ecg = ecg_raw.copy()

    # FILTERING #

    ecg_hamming = filtfilt(
        fir_hamming,
        [1.0],
        ecg
    )

    ecg_hann = filtfilt(
        fir_hann,
        [1.0],
        ecg
    )

    ecg_blackman = filtfilt(
        fir_blackman,
        [1.0],
        ecg
    )

    ecg_butter = filtfilt(
        b_butter,
        a_butter,
        ecg
    )

    ecg_cheby = filtfilt(
        b_cheby,
        a_cheby,
        ecg
    )

    ecg_ellip = filtfilt(
        b_ellip,
        a_ellip,
        ecg
    )

    # NOISE #

    noise_hamming = ecg - ecg_hamming
    noise_hann = ecg - ecg_hann
    noise_blackman = ecg - ecg_blackman

    noise_butter = ecg - ecg_butter
    noise_cheby = ecg - ecg_cheby
    noise_ellip = ecg - ecg_ellip

    # SNR #

    snr_hamming = calculate_snr(
        ecg_hamming,
        noise_hamming
    )

    snr_hann = calculate_snr(
        ecg_hann,
        noise_hann
    )

    snr_blackman = calculate_snr(
        ecg_blackman,
        noise_blackman
    )

    snr_butter = calculate_snr(
        ecg_butter,
        noise_butter
    )

    snr_cheby = calculate_snr(
        ecg_cheby,
        noise_cheby
    )

    snr_ellip = calculate_snr(
        ecg_ellip,
        noise_ellip
    )

    # SEMUA FILTER #

    filters = {

        "fir_hamming": {
            "signal": ecg_hamming,
            "snr": snr_hamming
        },

        "fir_hann": {
            "signal": ecg_hann,
            "snr": snr_hann
        },

        "fir_blackman": {
            "signal": ecg_blackman,
            "snr": snr_blackman
        },

        "iir_butterworth": {
            "signal": ecg_butter,
            "snr": snr_butter
        },

        "iir_chebyshev": {
            "signal": ecg_cheby,
            "snr": snr_cheby
        },

        "iir_elliptic": {
            "signal": ecg_ellip,
            "snr": snr_ellip
        }
    }

    # MEMILIH FILTER TERBAIK #

    best_filter = max(
        filters,
        key=lambda x:
        filters[x]["snr"]
    )

    best_signal = filters[
        best_filter
    ]["signal"]

    best_snr = filters[
        best_filter
    ]["snr"]

    # Z-SCORE NORMALIZATION #

    best_signal_norm = zscore(
        best_signal
    )

    # RETURN #

    return {

        "raw_ecg": ecg_raw,

        "notch_ecg": ecg,

        "filters": filters,

        "best_filter": best_filter,

        "best_signal": best_signal,

        "best_signal_norm": best_signal_norm,

        "best_snr": best_snr
    }

# FUNCTION PLOT PLOTTING #

def save_separate_plots(hasil, filename, output_folder):

    raw = hasil["raw_ecg"]
    filters = hasil["filters"]
    base_name = filename.replace('.csv', '')   

    plot_configs = {
        "iir_butterworth": {"title": "IIR Butterworth", "color": "blue"},
        "iir_chebyshev": {"title": "IIR Chebyshev Tipe I", "color": "darkorange"},
        "iir_elliptic": {"title": "IIR Elliptic", "color": "purple"},
        "fir_hamming": {"title": "FIR Hamming Window", "color": "green"},
        "fir_hann": {"title": "FIR Hann Window", "color": "cyan"},
        "fir_blackman": {"title": "FIR Blackman Window", "color": "magenta"}
    }

    # Membuat 6 file gambar perbandingan individu (2 plot atas-bawah per gambar) #
    for key, config in plot_configs.items():
        fig, axs = plt.subplots(2, 1, figsize=(12, 6))
        
        # Subplot Atas: Sinyal Mentah/Raw #
        axs[0].plot(raw, color='red', alpha=0.6)
        axs[0].set_title(f"Raw ECG Signal")
        axs[0].grid(True)
        
        # Subplot Bawah: Sinyal Terfilter #
        axs[1].plot(filters[key]["signal"], color=config["color"])
        axs[1].set_title(f"Filtered ECG ({config['title']} - SNR: {filters[key]['snr']:.2f} dB)")
        axs[1].grid(True)
        
        plt.tight_layout()
        img_name = f"{base_name}_vs_{key}.png"
        plt.savefig(os.path.join(output_folder, "plot", img_name), dpi=150)
        plt.close()

    # Membuat 1 file gambar rangkuman perbandingan keseluruhan #
    plt.figure(figsize=(14, 7))
    plt.plot(raw, color='red', alpha=0.3, label='Raw ECG', linewidth=1)
    
    colors = ['blue', 'darkorange', 'purple', 'green', 'cyan', 'magenta']
    for (key, config), color in zip(plot_configs.items(), colors):
        plt.plot(filters[key]["signal"], color=color, label=f"{config['title']} ({filters[key]['snr']:.2f} dB)", alpha=0.8)
        
    plt.title(f"Rangkuman Perbandingan Seluruh Hasil Filter - {base_name}\nBest Filter: {hasil['best_filter']} ({hasil['best_snr']:.2f} dB)", fontsize=12, fontweight='bold')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    
    summary_img_name = f"{base_name}_keseluruhan_komparasi.png"
    plt.savefig(os.path.join(output_folder, "plot", summary_img_name), dpi=150)
    plt.close()

# FUNCTION SAVE DATASET #

def process_dataset(
    input_folder,
    output_folder
):

    folders = [
        "raw_ecg",
        "notch_ecg",
        "fir_hamming",
        "fir_hann",
        "fir_blackman",
        "iir_butterworth",
        "iir_chebyshev",
        "iir_elliptic",
        "zscore_normalization",
        "plot"
    ]

    for folder in folders:
        os.makedirs(
            os.path.join(output_folder, folder),
            exist_ok=True
        )

    snr_results = []

    # LOOP FILE CSV #

    for file in os.listdir(input_folder):

        if file.endswith(".csv"):

            filepath = os.path.join(input_folder, file)
            print(f"\nMemproses: {file}")

            df = pd.read_csv(filepath)
            ecg = df.iloc[:, 1].dropna().values
            ecg = ecg.astype(float)

            if len(ecg) < 100:
                print(f"{file} terlalu pendek")
                continue

            # FILTERING #

            hasil = filter_ecg(ecg)
            filters = hasil["filters"]

            # SAVE RAW ECG #

            pd.DataFrame({
                "Raw_ECG": hasil["raw_ecg"]
            }).to_csv(
                os.path.join(output_folder, "raw_ecg", file),
                index=False
            )

            # SAVE NOTCH FILTERED ECG #

            pd.DataFrame({
                "Notch_ECG": hasil["notch_ecg"]
            }).to_csv(
                os.path.join(output_folder, "notch_ecg", file),
                index=False
            )

            # SAVE FILTER #

            for filter_name in filters:
                pd.DataFrame({
                    "Filtered_ECG": filters[filter_name]["signal"]
                }).to_csv(
                    os.path.join(output_folder, filter_name, file),
                    index=False
                )

            # SAVE ZSCORE #

            pd.DataFrame({
                "Normalized_ECG": hasil["best_signal_norm"]
            }).to_csv(
                os.path.join(output_folder, "zscore_normalization", file),
                index=False
            )

            # CALL PLOT FUNCTION #
            
            save_separate_plots(hasil, file, output_folder)

            # SAVE SNR #

            snr_results.append({
                "File": file,
                "FIR_Hamming_SNR_dB": filters["fir_hamming"]["snr"],
                "FIR_Hann_SNR_dB": filters["fir_hann"]["snr"],
                "FIR_Blackman_SNR_dB": filters["fir_blackman"]["snr"],
                "Butterworth_SNR_dB": filters["iir_butterworth"]["snr"],
                "Chebyshev_SNR_dB": filters["iir_chebyshev"]["snr"],
                "Elliptic_SNR_dB": filters["iir_elliptic"]["snr"],
                "Best_Filter": hasil["best_filter"],
                "Best_SNR": hasil["best_snr"]
            })

            print(f"{file} selesai")

    # SAVE SUMMARY SNR #

    snr_summary = pd.DataFrame(snr_results)
    snr_summary.to_csv(
        os.path.join(output_folder, "snr_summary.csv"),
        index=False
    )

    print("\n================================")
    print("SEMUA FILE SELESAI")
    print("================================")

# MAIN #

if __name__ == '__main__':

    input_folder = r'D:\Tugas\TA_WILDAN\dataset_terbaru'
    output_folder = r'D:\Tugas\TA_WILDAN\OUTPUT_FILTER_terbaru'

    process_dataset(
        input_folder,
        output_folder
    )