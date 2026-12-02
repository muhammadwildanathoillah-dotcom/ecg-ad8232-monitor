# =====================================================
# fitur.py (VERSI MODULAR)
# =====================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.stats import zscore

# =====================================================
# PARAMETER
# =====================================================

FS = 200
# FS = 200

# =====================================================
# FUNCTION MENENTUKAN FILTER TERBAIK
# =====================================================

def get_best_filter(snr_file):

    snr_df = pd.read_csv(snr_file)

    mean_snr = {

        "fir_hamming":
            snr_df[
                "FIR_Hamming_SNR_dB"
            ].mean(),

        "fir_hann":
            snr_df[
                "FIR_Hann_SNR_dB"
            ].mean(),

        "fir_blackman":
            snr_df[
                "FIR_Blackman_SNR_dB"
            ].mean(),

        "iir_butterworth":
            snr_df[
                "Butterworth_SNR_dB"
            ].mean(),

        "iir_chebyshev":
            snr_df[
                "Chebyshev_SNR_dB"
            ].mean(),

        "iir_elliptic":
            snr_df[
                "Elliptic_SNR_dB"
            ].mean()
    }

    best_filter = max(
        mean_snr,
        key=mean_snr.get
    )

    return best_filter, mean_snr

# =====================================================
# FUNCTION FEATURE EXTRACTION REALTIME
# =====================================================

def extract_feature(ecg_signal):

    ecg = np.array(
        ecg_signal,
        dtype=float
    )

    # =============================================
    # NORMALISASI Z-SCORE
    # =============================================

    ecg_norm = zscore(ecg)

    # =============================================
    # THRESHOLD
    # =============================================

    threshold = (

        np.mean(ecg_norm)

        + 0.8 * np.std(ecg_norm)
    )

    # =============================================
    # DETEKSI R-PEAK
    # =============================================

    # peaks, properties = find_peaks(

    #     ecg_norm,

    #     height=threshold,

    #     distance=int(FS * 0.6),

    #     prominence=np.std(ecg_norm) * 0.5,

    #     width=1
    # )

    threshold = np.mean(ecg_norm) + 2.2 * np.std(ecg_norm)

    peaks, properties = find_peaks(
        ecg_norm,
        height=threshold,
        distance=int(FS * 0.6),
        prominence=np.std(ecg_norm) * 0.8,
        width=1
    )

    rpeak_amplitude_mv = (ecg[peaks] * 5000) / 1023

    # =============================================
    # DEFAULT OUTPUT
    # =============================================

    rr_interval = 0

    heart_rate = 0

    classification = "Tidak Normal"

    # =============================================
    # RR INTERVAL
    # =============================================

    if len(peaks) >= 2:

        rr = np.diff(peaks) / FS

        rr_interval = float(
            np.mean(rr)
        )

        # =========================================
        # HEART RATE
        # =========================================

        if rr_interval > 0:

            heart_rate = float(
                60 / rr_interval
            )

        # =========================================
        # KLASIFIKASI
        # =========================================

        if 60 <= heart_rate <= 100:

            classification = "Normal"

    # =============================================
    # RETURN
    # =============================================

    return {

        "normalized_ecg": ecg_norm,

        "rpeak_index":
            peaks.tolist(),

        "rpeak_value":
            ecg_norm[peaks].tolist(),

        "rpeak_amplitude_mv":
            rpeak_amplitude_mv.tolist(),

        "jumlah_rpeak":
            len(peaks),

        "rr_interval":
            rr_interval,

        "heart_rate":
            heart_rate,

        "classification":
            classification
    }

# =====================================================
# FUNCTION PROSES DATASET
# =====================================================

def process_feature_dataset(

    base_folder
):

    # =============================================
    # FILE SNR
    # =============================================

    snr_file = os.path.join(

        base_folder,

        "snr_summary.csv"
    )

    # =============================================
    # FOLDER OUTPUT
    # =============================================

    feature_folder = os.path.join(

        base_folder,

        "feature_extraction"
    )

    os.makedirs(
        feature_folder,
        exist_ok=True
    )

    # =============================================
    # FILTER TERBAIK
    # =============================================

    best_filter, mean_snr = \
        get_best_filter(snr_file)

    print("\n====================================")
    print("HASIL PERBANDINGAN FILTER")
    print("====================================")

    for k, v in mean_snr.items():

        print(f"{k} : {v:.2f} dB")

    print("\n====================================")
    print(f"FILTER TERBAIK : {best_filter}")
    print("====================================")

    # =============================================
    # FOLDER FILTER TERBAIK
    # =============================================

    best_filter_folder = os.path.join(

        base_folder,

        best_filter
    )

    # =============================================
    # LIST SUMMARY
    # =============================================

    feature_results = []

    # =============================================
    # LOOP FILE
    # =============================================

    for file in os.listdir(

        best_filter_folder
    ):

        if file.endswith(".csv"):

            print(f"\nMemproses: {file}")

            filepath = os.path.join(

                best_filter_folder,

                file
            )

            # =====================================
            # MEMBACA ECG
            # =====================================

            df = pd.read_csv(filepath)

            ecg = df.iloc[:, 0] \
                .dropna() \
                .values

            ecg = ecg.astype(float)

            # =====================================
            # FEATURE EXTRACTION
            # =====================================

            hasil = extract_feature(
                ecg
            )

            # =====================================
            # VALIDASI R-PEAK
            # =====================================

            if hasil[
                "jumlah_rpeak"
            ] < 2:

                print(
                    f"{file} peak terlalu sedikit"
                )

                continue

            # =====================================
            # RR INTERVAL ARRAY
            # =====================================

            peaks = np.array(
                hasil["rpeak_index"]
            )

            rr_interval_array = \
                np.diff(peaks) / FS

            # =====================================
            # SAVE SUMMARY
            # =====================================

            feature_results.append({

                "File": file,

                "Filter_Terbaik":
                    best_filter,

                "Jumlah_R_Peak":
                    hasil["jumlah_rpeak"],

                "Mean_RR_Interval_s":
                    hasil["rr_interval"],

                "Heart_Rate_BPM":
                    hasil["heart_rate"],

                "Classification":
                    hasil["classification"]
            })

            # =====================================
            # SAVE R-PEAK CSV
            # =====================================

            peak_df = pd.DataFrame({

                "R_Peak_Index":
                    peaks[:-1],

                "R_Peak_Time_s":
                    peaks[:-1] / FS,

                "R_Peak_Amplitude_mV":
                    hasil["rpeak_amplitude_mv"][:-1],

                "RR_Interval_s":
                    rr_interval_array
            })

            peak_df.to_csv(

                os.path.join(

                    feature_folder,

                    file.replace(
                        ".csv",
                        "_rpeak.csv"
                    )
                ),

                index=False
            )

            # =====================================
            # PLOT ECG
            # =====================================

            plt.figure(
                figsize=(14, 5)
            )

            plt.plot(

                hasil["normalized_ecg"],

                label='Normalized ECG'
            )

            plt.plot(

                hasil["rpeak_index"],

                hasil["rpeak_value"],

                "rx",

                markersize=8,

                label='R-Peak'
            )

            plt.title(

                # f"{file}\n"

                f"Filter : {best_filter}\n"

                # f"Heart Rate : "
                # f"{hasil['heart_rate']:.2f} BPM\n"

                # f"Status : "
                # f"{hasil['classification']}"
            )

            plt.xlabel("Sample")

            plt.ylabel("Amplitude")

            plt.legend()

            plt.grid(True)

            plt.tight_layout()

            # =====================================
            # SAVE PLOT
            # =====================================

            plt.savefig(

                os.path.join(

                    feature_folder,

                    file.replace(
                        ".csv",
                        "_plot.png"
                    )
                )
            )

            plt.close()

            print(f"{file} selesai")

    # =============================================
    # SAVE SUMMARY CSV
    # =============================================

    feature_summary = pd.DataFrame(
        feature_results
    )

    feature_summary.to_csv(

        os.path.join(

            feature_folder,

            "feature_summary.csv"
        ),

        index=False
    )

    # =============================================
    # SELESAI
    # =============================================

    print("\n====================================")
    print("FEATURE EXTRACTION SELESAI")
    print("====================================")

# =====================================================
# MAIN
# =====================================================

if __name__ == '__main__':

    base_folder = \
        r'D:\Tugas\TA_WILDAN\OUTPUT_FILTER_terbaru'

    process_feature_dataset(
        base_folder
    )