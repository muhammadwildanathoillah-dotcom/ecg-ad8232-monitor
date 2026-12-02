# =====================================================
# INTERFACE.PY (ALL IN ONE)
# ECG REALTIME MONITORING & ANALYSIS
# =====================================================

from flask import (
    Flask,
    render_template,
    jsonify,
    request
)

import threading
import serial
import serial.tools.list_ports
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from scipy.signal import (
    firwin,
    butter,
    cheby1,
    ellip,
    filtfilt,
    iirnotch,
    find_peaks
)

from scipy.stats import zscore

# =====================================================
# FLASK
# =====================================================

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# =====================================================
# DETEKSI SERIAL
# =====================================================

available_ports = []

ports = serial.tools.list_ports.comports()

for port in ports:

    available_ports.append(
        port.device
    )

BAUD_RATE = 9600

arduino = None

try:

    if len(available_ports) == 0:

        print("\nArduino tidak ditemukan")

    else:

        SERIAL_PORT = available_ports[0]

        arduino = serial.Serial(

            SERIAL_PORT,

            BAUD_RATE,

            timeout=1
        )

        time.sleep(2)

        print(
            "Arduino berhasil terkoneksi"
        )

except Exception as e:

    print(
        "\nGagal membuka serial:",
        e
    )

    arduino = None

# =====================================================
# GLOBAL VARIABLE
# =====================================================

raw_ecg = []

filtered_ecg = []

running = False

start_time = 0

RECORD_DURATION = 10

best_filter_name = ""

best_snr_value = 0

heart_rate_value = 0

rr_interval_value = 0

classification_value = ""

rpeak_index = []

rpeak_value = []

rpeak_amplitude = []

# =====================================================
# PARAMETER FILTER
# =====================================================

FS = 30
# FS = 200

LOWCUT = 0.5

HIGHCUT = 10

FIR_ORDER = 21

IIR_ORDER = 4

NOTCH_FREQ = 50

Q_FACTOR = 30

# =====================================================
# NORMALISASI FREKUENSI
# =====================================================

nyquist = FS / 2

low = LOWCUT / nyquist

high = HIGHCUT / nyquist

# =====================================================
# FIR FILTER
# =====================================================

fir_hamming = firwin(

    FIR_ORDER,

    [LOWCUT, HIGHCUT],

    pass_zero=False,

    fs=FS,

    window="hamming"

)

fir_hann = firwin(

    FIR_ORDER,

    [LOWCUT, HIGHCUT],

    pass_zero=False,

    fs=FS,

    window="hann"

)

fir_blackman = firwin(

    FIR_ORDER,

    [LOWCUT, HIGHCUT],

    pass_zero=False,

    fs=FS,

    window="blackman"

)

# =====================================================
# IIR FILTER
# =====================================================

b_butter, a_butter = butter(

    IIR_ORDER,

    [low, high],

    btype="band"

)

b_cheby, a_cheby = cheby1(

    IIR_ORDER,

    1,

    [low, high],

    btype="band"

)

b_ellip, a_ellip = ellip(

    IIR_ORDER,

    1,

    40,

    [low, high],

    btype="band"

)

# =====================================================
# NOTCH FILTER
# =====================================================

if NOTCH_FREQ < nyquist:

    b_notch, a_notch = iirnotch(

        NOTCH_FREQ,

        Q_FACTOR,

        fs=FS

    )

    use_notch = True

else:

    use_notch = False

# =====================================================
# FUNCTION HITUNG SNR
# =====================================================

def calculate_snr(

        signal,

        noise

):

    signal_power = np.mean(

        signal ** 2

    )

    noise_power = np.mean(

        noise ** 2

    )

    if noise_power == 0:

        return 0

    snr = 10 * np.log10(

        signal_power /

        noise_power

    )

    return snr

# =====================================================
# FUNCTION FILTER ECG
# =====================================================

def filter_ecg(ecg_signal):

    ecg_raw = np.array(
        ecg_signal,
        dtype=float
    )

    # =============================================
    # NOTCH FILTER
    # =============================================

    if use_notch:

        ecg = filtfilt(

            b_notch,

            a_notch,

            ecg_raw

        )

    else:

        ecg = ecg_raw.copy()

    # =============================================
    # FIR FILTER
    # =============================================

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

    # =============================================
    # IIR FILTER
    # =============================================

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

    # =============================================
    # NOISE
    # =============================================

    noise_hamming = ecg - ecg_hamming

    noise_hann = ecg - ecg_hann

    noise_blackman = ecg - ecg_blackman

    noise_butter = ecg - ecg_butter

    noise_cheby = ecg - ecg_cheby

    noise_ellip = ecg - ecg_ellip

    # =============================================
    # SNR
    # =============================================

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

    # =============================================
    # SEMUA FILTER
    # =============================================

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

    # =============================================
    # PILIH FILTER TERBAIK
    # =============================================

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

    # =============================================
    # Z-SCORE NORMALIZATION
    # =============================================

    best_signal_norm = zscore(

        best_signal

    )

    # =============================================
    # RETURN
    # =============================================

    return {

        "raw_ecg": ecg_raw,

        "notch_ecg": ecg,

        "filters": filters,

        "best_filter": best_filter,

        "best_signal": best_signal,

        "best_signal_norm": best_signal_norm,

        "best_snr": best_snr

    }

# =====================================================
# FUNCTION FEATURE EXTRACTION
# =====================================================

def extract_feature(ecg_signal):

    ecg = np.array(

        ecg_signal,

        dtype=float

    )

    # =============================================
    # NORMALISASI Z-SCORE
    # =============================================

    ecg_norm = zscore(

        ecg

    )

    # =============================================
    # THRESHOLD
    # =============================================

    threshold = (

        np.mean(ecg_norm)

        +

        0.8 *

        np.std(ecg_norm)

    )

    # =============================================
    # DETEKSI R-PEAK
    # =============================================

    threshold = np.mean(ecg_norm) + 2.2 * np.std(ecg_norm)

    peaks, properties = find_peaks(
        ecg_norm,
        height=threshold,
        distance=int(FS * 0.6),
        prominence=np.std(ecg_norm) * 0.8,
        width=1
    )

    # =============================================
    # KONVERSI ADC → mV
    # =============================================

    rpeak_amplitude_mv = (

        ecg[peaks]

        * 5000

        / 1023

    )

    # =============================================
    # DEFAULT
    # =============================================

    rr_interval = 0

    heart_rate = 0

    classification = "Tidak Normal"

    # =============================================
    # RR INTERVAL
    # =============================================

    if len(peaks) >= 2:

        rr = np.diff(

            peaks

        ) / FS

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

        "normalized_ecg":

            ecg_norm,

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
# ECG REALTIME THREAD
# =====================================================

def read_ecg():

    global raw_ecg
    global filtered_ecg

    global running

    global start_time

    global best_filter_name
    global best_snr_value

    global heart_rate_value
    global rr_interval_value
    global classification_value

    global rpeak_index
    global rpeak_value
    global rpeak_amplitude

    if arduino is None:

        return

    raw_ecg = []

    filtered_ecg = []

    start_time = time.time()

    while running:

        try:

            # =====================================
            # AUTO STOP 10 DETIK
            # =====================================

            elapsed_time = time.time() - start_time

            if elapsed_time >= RECORD_DURATION:

                df = pd.DataFrame({

                    "raw_ecg": raw_ecg

                })

                filename = f"ecg_record_{int(time.time())}.csv"

                df.to_csv(

                    filename,

                    index=False

                )

                print(

                    f"Perekaman selesai : {filename}"

                )

                running = False

                break

            # =====================================
            # MEMBACA SERIAL
            # =====================================

            line = arduino.readline()

            value = line.decode(

                errors="ignore"

            ).strip()

            if value == "":

                continue

            value = float(value)

            raw_ecg.append(value)

            # =====================================
            # BUFFER GRAFIK
            # =====================================

            if len(raw_ecg) > 300:

                raw_ecg.pop(0)

            # =====================================
            # MULAI FILTER JIKA DATA CUKUP
            # =====================================

            if len(raw_ecg) >= 50:

                hasil_filter = filter_ecg(

                    raw_ecg

                )

                filtered_ecg = hasil_filter[
                    "best_signal_norm"
                ].tolist()

                best_filter_name = hasil_filter[
                    "best_filter"
                ]

                best_snr_value = float(
                    hasil_filter[
                        "best_snr"
                    ]
                )

                hasil_fitur = extract_feature(
                    filtered_ecg
                )

                heart_rate_value = float(
                    hasil_fitur[
                        "heart_rate"
                    ]
                )

                rr_interval_value = float(
                    hasil_fitur[
                        "rr_interval"
                    ]
                )

                classification_value = hasil_fitur[
                    "classification"
                ]

                rpeak_index = hasil_fitur[
                    "rpeak_index"
                ]

                rpeak_value = hasil_fitur[
                    "rpeak_value"
                ]

                rpeak_amplitude = hasil_fitur[
                    "rpeak_amplitude_mv"
                ]

        except ValueError:

            continue

        except Exception as e:

            print(

                "Realtime Error :",

                e

            )

            running = False

# =====================================================
# HALAMAN 1 : REALTIME MONITORING
# =====================================================

@app.route('/')
def index():

    return render_template(

        'index.html'

    )


# =====================================================
# START ECG
# =====================================================

@app.route('/start')

def start():

    global running

    if arduino is None:

        return "Arduino belum terkoneksi", 400

    if not running:

        running = True

        thread = threading.Thread(

            target=read_ecg

        )

        thread.daemon = True

        thread.start()

    return "ECG Started"


# =====================================================
# STOP ECG
# =====================================================

@app.route('/stop')

def stop():

    global running

    running = False

    return "ECG Stopped"


# =====================================================
# KIRIM DATA REALTIME KE WEB
# =====================================================

@app.route('/data')

def data():

    return jsonify({

        "filtered_ecg": filtered_ecg,

        "best_filter": best_filter_name,

        "best_snr": best_snr_value,

        "heart_rate": heart_rate_value,

        "rr_interval": rr_interval_value,

        "classification": classification_value,

        "rpeak_x": rpeak_index,

        "rpeak_y": rpeak_value,

        "rpeak_amplitude": rpeak_amplitude

    })


# =====================================================
# HALAMAN ANALISIS CSV
# =====================================================

@app.route('/analysis')

def analysis():

    return render_template(

        'analysis.html'

    )

# =====================================================
# UPLOAD CSV
# =====================================================

@app.route('/upload', methods=['POST'])

def upload_file():

    if 'file' not in request.files:

        return jsonify({

            "error": "Tidak ada file"

        }), 400

    file = request.files['file']

    if file.filename == "":

        return jsonify({

            "error": "Nama file kosong"

        }), 400

    if not file.filename.endswith(".csv"):

        return jsonify({

            "error": "File harus CSV"

        }), 400

    filepath = os.path.join(

        app.config['UPLOAD_FOLDER'],

        file.filename

    )

    file.save(filepath)

    try:

        df = pd.read_csv(filepath)

        if "raw_ecg" not in df.columns:

            return jsonify({

                "error":

                "Kolom raw_ecg tidak ditemukan"

            }), 400

        csv_raw = df["raw_ecg"].dropna().tolist()

        if len(csv_raw) < 50:

            return jsonify({

                "error": "Jumlah data minimal 50"

            }), 400

        # ==========================================
        # FILTER ECG
        # ==========================================

        hasil_filter = filter_ecg(csv_raw)

        csv_filtered = hasil_filter[
            "best_signal_norm"
        ].tolist()

        best_filter = hasil_filter[
            "best_filter"
        ]

        best_snr = float(
            hasil_filter[
                "best_snr"
            ]
        )

        # ==========================================
        # FEATURE EXTRACTION
        # ==========================================

        hasil_fitur = extract_feature(

            csv_filtered

        )

        heart_rate = float(

            hasil_fitur[
                "heart_rate"
            ]

        )

        rr_interval = float(

            hasil_fitur[
                "rr_interval"
            ]

        )

        classification = hasil_fitur[
            "classification"
        ]

        rpeak_x = hasil_fitur[
            "rpeak_index"
        ]

        rpeak_y = hasil_fitur[
            "rpeak_value"
        ]

        rpeak_amp = hasil_fitur[
            "rpeak_amplitude_mv"
        ]

        # ==========================================
        # RETURN JSON
        # ==========================================

        return jsonify({

            "filtered_ecg": csv_filtered,

            "best_filter": best_filter,

            "best_snr": best_snr,

            "heart_rate": heart_rate,

            "rr_interval": rr_interval,

            "classification": classification,

            "rpeak_x": rpeak_x,

            "rpeak_y": rpeak_y,

            "rpeak_amplitude": rpeak_amp

        })

    except Exception as e:

        return jsonify({

            "error": str(e)

        }), 500


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True,

        use_reloader=False

    )