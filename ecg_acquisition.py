import serial
import csv
import matplotlib.pyplot as plt
import numpy as np
import os
import time

# ==========================================
# KONFIGURASI SERIAL
# ==========================================
PORT = "COM3"
BAUD = 9600
# BAUD = 115200

ser = serial.Serial(PORT, BAUD, timeout=1)

# ==========================================
# AUTO NAMA FILE
# ==========================================
index = 1
while os.path.exists(f"pasien_{index}.csv"):
    index += 1

filename = f"pasien_{index}.csv"

print(f"File akan disimpan sebagai: {filename}")
print("Tekan ENTER untuk mulai merekam selama 10 detik...")
input()

# Bersihkan buffer serial
ser.reset_input_buffer()

data_amplitudo = []

print("Recording dimulai...")

durasi_perekaman = 10.0  # detik
start_time = time.time()

# ==========================================
# PEMBACAAN DATA
# ==========================================
while (time.time() - start_time) < durasi_perekaman:

    if ser.in_waiting:

        line = ser.readline().decode(errors="ignore").strip()

        if line == "":
            continue

        try:
            nilai_adc = int(line)

            # Konversi ADC ke Volt (Arduino Nano 5V)
            nilai_volt = (nilai_adc * 5.0) / 1023.0

            data_amplitudo.append(nilai_volt)

        except ValueError:
            continue

# Tutup serial
ser.close()

print("\nRecording selesai.")

# ==========================================
# HITUNG SAMPLING RATE
# ==========================================
jumlah_data = len(data_amplitudo)

if jumlah_data == 0:
    print("Tidak ada data yang diterima.")
    exit()

fs = jumlah_data / durasi_perekaman
time_step = 1000 / fs          # ms per sampel
timestamps = np.arange(jumlah_data) * time_step

print(f"Jumlah Sampel : {jumlah_data}")
print(f"Sampling Rate : {fs:.2f} Hz")
print(f"Interval Waktu: {time_step:.3f} ms")

# ==========================================
# SIMPAN CSV
# ==========================================
with open(filename, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Time (ms)", "Nilai (Volt)"])

    for t, nilai in zip(timestamps, data_amplitudo):
        writer.writerow([f"{t:.3f}", f"{nilai:.6f}"])

print(f"Data berhasil disimpan ke {filename}")

# ==========================================
# TAMPILKAN GRAFIK
# ==========================================
plt.figure(figsize=(12,4))

plt.plot(
    timestamps,
    data_amplitudo,
    color="red",
    linewidth=1,
    label="ECG"
)

plt.title("Sinyal ECG")
plt.xlabel("Time (ms)")
plt.ylabel("Voltage (V)")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()