from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
from datetime import date, datetime, timedelta
from functools import lru_cache
import urllib.request
import json
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# ================================================================
# KALENDER HARI LIBUR NASIONAL INDONESIA (FALLBACK, kalau API mati)
# ================================================================
HARI_LIBUR = {
    # 2022
    date(2022, 1, 1), date(2022, 2, 1), date(2022, 3, 3), date(2022, 4, 15),
    date(2022, 4, 29), date(2022, 5, 2), date(2022, 5, 3), date(2022, 5, 4),
    date(2022, 5, 16), date(2022, 5, 26), date(2022, 6, 1), date(2022, 7, 9),
    date(2022, 7, 30), date(2022, 8, 17), date(2022, 10, 8), date(2022, 12, 25),
    # 2023
    date(2023, 1, 1), date(2023, 1, 22), date(2023, 1, 23), date(2023, 2, 18),
    date(2023, 3, 22), date(2023, 4, 7), date(2023, 4, 21), date(2023, 4, 22),
    date(2023, 4, 23), date(2023, 4, 19), date(2023, 4, 20), date(2023, 4, 24),
    date(2023, 5, 1), date(2023, 5, 18), date(2023, 6, 1), date(2023, 6, 2),
    date(2023, 6, 4), date(2023, 6, 29), date(2023, 7, 19), date(2023, 8, 17),
    date(2023, 9, 27), date(2023, 9, 28), date(2023, 12, 25), date(2023, 12, 26),
    # 2024
    date(2024, 1, 1), date(2024, 2, 8), date(2024, 2, 9), date(2024, 2, 10),
    date(2024, 3, 11), date(2024, 3, 29), date(2024, 4, 8), date(2024, 4, 9),
    date(2024, 4, 10), date(2024, 4, 11), date(2024, 4, 12), date(2024, 5, 1),
    date(2024, 5, 9), date(2024, 5, 23), date(2024, 6, 1), date(2024, 6, 17),
    date(2024, 6, 18), date(2024, 7, 7), date(2024, 8, 17), date(2024, 12, 25),
    date(2024, 12, 26),
    # 2025
    date(2025, 1, 1), date(2025, 1, 27), date(2025, 1, 28), date(2025, 1, 29),
    date(2025, 3, 29), date(2025, 3, 31), date(2025, 4, 18), date(2025, 5, 1),
    date(2025, 5, 29), date(2025, 6, 1), date(2025, 6, 6), date(2025, 6, 27),
    date(2025, 8, 17), date(2025, 9, 5), date(2025, 12, 25), date(2025, 12, 26),
    # 2026 (sesuai SKB 3 Menteri, ditetapkan 19 September 2025: 17 hari
    # libur nasional + 8 hari cuti bersama = 25 hari total)
    date(2026, 1, 1),   # Tahun Baru
    date(2026, 1, 16),  # Isra Mikraj
    date(2026, 2, 16),  # Cuti Bersama Imlek
    date(2026, 2, 17),  # Tahun Baru Imlek
    date(2026, 3, 18),  # Cuti Bersama Nyepi
    date(2026, 3, 19),  # Hari Suci Nyepi
    date(2026, 3, 20),  # Cuti Bersama Idulfitri
    date(2026, 3, 21),  # Idulfitri (hari 1)
    date(2026, 3, 22),  # Idulfitri (hari 2)
    date(2026, 3, 23),  # Cuti Bersama Idulfitri
    date(2026, 3, 24),  # Cuti Bersama Idulfitri
    date(2026, 4, 3),   # Wafat Yesus Kristus
    date(2026, 4, 5),   # Paskah
    date(2026, 5, 1),   # Hari Buruh
    date(2026, 5, 14),  # Kenaikan Yesus Kristus
    date(2026, 5, 15),  # Cuti Bersama Kenaikan Yesus Kristus
    date(2026, 5, 27),  # Iduladha
    date(2026, 5, 28),  # Cuti Bersama Iduladha
    date(2026, 5, 31),  # Waisak
    date(2026, 6, 1),   # Hari Lahir Pancasila
    date(2026, 6, 16),  # 1 Muharam
    date(2026, 8, 17),  # Proklamasi Kemerdekaan
    date(2026, 8, 25),  # Maulid Nabi Muhammad SAW
    date(2026, 12, 24), # Cuti Bersama Natal
    date(2026, 12, 25), # Natal
}

HOLIDAY_API_URL = "https://libur.deno.dev/api"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_libur")
os.makedirs(CACHE_DIR, exist_ok=True)


def _ambil_libur_dari_api(tahun: int):
    """Ambil daftar hari libur nasional 1 tahun dari API publik (dgn cache lokal)."""
    cache_file = os.path.join(CACHE_DIR, f"{tahun}.json")

    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {date.fromisoformat(d) for d in data}
        except Exception:
            pass

    try:
        url = f"{HOLIDAY_API_URL}?year={tahun}"
        with urllib.request.urlopen(url, timeout=5) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        tanggal_libur = []
        items = raw if isinstance(raw, list) else raw.get("data", raw.get("results", []))
        for item in items:
            tgl = item.get("date") or item.get("holiday_date")
            if tgl:
                tanggal_libur.append(tgl)

        if not tanggal_libur:
            return None

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(tanggal_libur, f)

        return {date.fromisoformat(d) for d in tanggal_libur}
    except Exception:
        return None


@lru_cache(maxsize=None)
def get_hari_libur_tahun(tahun: int) -> frozenset:
    """
    Hari libur nasional 1 tahun: API dulu, fallback ke HARI_LIBUR hardcode.

    CATATAN PERBAIKAN BUG (penting untuk data HARIAN): sebelumnya fungsi ini
    TIDAK di-cache di memori. Untuk data bulanan (~34 baris) ini nggak
    kerasa, tapi begitu dipakai untuk data HARIAN (ratusan-ribuan baris),
    setiap baris yang tahunnya belum ke-cache ke file akan MENCOBA ULANG
    network call ke API hari libur (timeout 5 detik) SATU PER SATU -- kalau
    API sedang tidak bisa diakses (mis. jaringan diblokir/firewall), ini
    bisa membuat 1 kali training jadi berjalan bermenit-menit atau bahkan
    macet. @lru_cache memastikan network call (atau fallback) untuk satu
    tahun cuma dieksekusi SEKALI per proses, sisanya diambil dari memori.
    """
    dari_api = _ambil_libur_dari_api(tahun)
    if dari_api:
        return frozenset(dari_api)
    return frozenset(d for d in HARI_LIBUR if d.year == tahun)


PEAK_MONTHS = {1, 6, 7, 8, 12}  # Tahun baru, libur sekolah pertengahan tahun, Natal

IDUL_FITRI = {
    2022: date(2022, 5, 2),
    2023: date(2023, 4, 22),
    2024: date(2024, 4, 10),
    2025: date(2025, 3, 31),
    2026: date(2026, 3, 21),
    2027: date(2027, 3, 10),  # ESTIMASI, belum resmi -- cek ulang tiap tahun
}


def get_idul_fitri_tahun(tahun: int):
    """1 Syawal (hari pertama Idul Fitri) untuk tahun ybs. WAJIB diperbarui tiap tahun."""
    return IDUL_FITRI.get(tahun)


def cek_fase_ramadan_harian(tgl: date) -> dict:
    """
    Versi HARIAN (BARU): cek PERSIS apakah satu tanggal jatuh di masa Ramadan
    atau di 21 hari pasca-Lebaran. Jauh lebih presisi daripada versi pecahan
    bulanan karena tidak perlu diratakan -- satu tanggal cukup dicek langsung
    terhadap rentang tanggal Idul Fitri tahun terkait.
    """
    is_puasa = 0
    is_pasca = 0
    for tahun_ref in (tgl.year - 1, tgl.year, tgl.year + 1):
        idul_fitri = get_idul_fitri_tahun(tahun_ref)
        if not idul_fitri:
            continue
        ramadan_start = idul_fitri - timedelta(days=30)
        ramadan_end = idul_fitri - timedelta(days=1)
        pasca_end = idul_fitri + timedelta(days=21)
        if ramadan_start <= tgl <= ramadan_end:
            is_puasa = 1
        if idul_fitri <= tgl <= pasca_end:
            is_pasca = 1
    return {'is_puasa': is_puasa, 'is_pasca_lebaran': is_pasca}


def hitung_faktor_libur_bulanan(bulan: int, tahun: int) -> dict:
    """Dipakai endpoint BULANAN lama & endpoint /kalender-libur."""
    try:
        first = date(tahun, bulan, 1)
        if bulan == 12:
            last = date(tahun + 1, 1, 1) - timedelta(days=1)
        else:
            last = date(tahun, bulan + 1, 1) - timedelta(days=1)
    except ValueError:
        return {'n_hari_libur': 8, 'n_hari_kerja': 22, 'n_weekend': 8,
                'n_libur_nasional': 0, 'rasio_libur': 0.27, 'is_peak_month': 0}

    n_weekend = 0
    n_libur_nasional = 0
    total_hari = (last - first).days + 1
    libur_tahun_ini = get_hari_libur_tahun(tahun)

    d = first
    while d <= last:
        is_weekend = d.weekday() >= 5
        is_libnas = d in libur_tahun_ini
        if is_weekend:
            n_weekend += 1
        elif is_libnas:
            n_libur_nasional += 1
        d += timedelta(days=1)

    n_total_libur = n_weekend + n_libur_nasional
    n_hari_kerja = total_hari - n_total_libur
    rasio_libur = n_total_libur / total_hari
    is_peak = 1 if bulan in PEAK_MONTHS else 0

    return {
        'n_hari_libur': n_total_libur,
        'n_hari_kerja': n_hari_kerja,
        'n_weekend': n_weekend,
        'n_libur_nasional': n_libur_nasional,
        'rasio_libur': round(rasio_libur, 4),
        'is_peak_month': is_peak
    }


def cek_faktor_libur_harian(tgl: date) -> dict:
    """
    Versi HARIAN (BARU): cek status kalender untuk SATU tanggal spesifik.
    is_weekend dan is_libur_nasional dipisah (persis seperti versi bulanan)
    karena secara historis punya pengaruh yang berbeda terhadap kunjungan.
    """
    libur_tahun_ini = get_hari_libur_tahun(tgl.year)
    is_weekend = 1 if tgl.weekday() >= 5 else 0
    is_libnas = 1 if (tgl in libur_tahun_ini and not is_weekend) else 0
    is_peak = 1 if tgl.month in PEAK_MONTHS else 0
    return {
    'is_weekend': is_weekend,
    'is_libur_nasional': is_libnas,
    'is_peak_day': is_peak
}


# ================================================================
# DATA CUACA (Open-Meteo API, gratis tanpa API key)
# ================================================================
# Koordinat The Kaldera Toba (Desa Sibisa, Kec. Ajibata, Kab. Toba, Sumut).
# Resolusi API ~9km jadi titik ini cukup representatif untuk area sekitar.
KALDERA_LAT = 2.6333
KALDERA_LON = 98.9333

WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
CACHE_DIR_CUACA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_cuaca")
os.makedirs(CACHE_DIR_CUACA, exist_ok=True)

# Variabel cuaca yang diambil: curah hujan (mm/hari) & suhu maksimum (C).
# Sengaja tidak ambil terlalu banyak variabel supaya model tidak overfit ke
# fitur yang secara historis kemungkinan besar low-signal untuk keputusan
# wisatawan (mis. kelembapan, kecepatan angin, dsb).
WEATHER_DAILY_VARS = "precipitation_sum,temperature_2m_max"


def _ambil_cuaca_historis_dari_api(tahun: int):
    """
    Ambil cuaca HARIAN historis 1 tahun penuh dari Open-Meteo Historical
    Weather API (ERA5 reanalysis, gratis, tanpa API key). Di-cache lokal
    per tahun persis seperti pola cache_libur, supaya tidak nge-hit
    network berulang kali saat training (bisa ratusan/ribuan baris).
    """
    cache_file = os.path.join(CACHE_DIR_CUACA, f"{tahun}.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    # Jangan minta rentang yang mencakup hari ini/masa depan -- archive API
    # cuma punya data yang SUDAH terjadi (delay beberapa hari untuk data
    # paling baru).
    akhir = min(date(tahun, 12, 31), date.today() - timedelta(days=6))
    awal = date(tahun, 1, 1)
    if awal > akhir:
        return None

    try:
        url = (f"{WEATHER_ARCHIVE_URL}?latitude={KALDERA_LAT}&longitude={KALDERA_LON}"
               f"&start_date={awal.isoformat()}&end_date={akhir.isoformat()}"
               f"&daily={WEATHER_DAILY_VARS}&timezone=Asia%2FJakarta")
        with urllib.request.urlopen(url, timeout=8) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        daily = raw.get("daily", {})
        tanggal_list = daily.get("time", [])
        hujan_list = daily.get("precipitation_sum", [])
        suhu_list = daily.get("temperature_2m_max", [])
        if not tanggal_list:
            return None

        hasil = {
            t: {"curah_hujan_mm": h, "suhu_maks": s}
            for t, h, s in zip(tanggal_list, hujan_list, suhu_list)
        }

        # Hanya simpan ke cache kalau tahunnya sudah selesai penuh (31 Des
        # sudah lewat) -- kalau belum, jangan di-cache permanen supaya
        # sisa hari di tahun berjalan tetap di-refresh tiap kali dipanggil.
        if akhir == date(tahun, 12, 31):
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(hasil, f)

        return hasil
    except Exception:
        return None


@lru_cache(maxsize=None)
def get_cuaca_historis_tahun(tahun: int) -> dict:
    """Cuaca historis 1 tahun, di-cache di memori (sama alasannya seperti
    get_hari_libur_tahun -- hindari network call berulang per baris saat
    training data harian)."""
    hasil = _ambil_cuaca_historis_dari_api(tahun)
    return hasil if hasil else {}


@lru_cache(maxsize=1)
def get_cuaca_forecast() -> dict:
    """
    Prakiraan cuaca 16 hari ke depan dari hari ini (batas maksimal Open-
    Meteo Forecast API). Di-cache di memori PER PROSES supaya 1 kali
    training/prediksi cuma manggil API ini sekali, bukan per hari yang
    diprediksi.
    """
    try:
        url = (f"{WEATHER_FORECAST_URL}?latitude={KALDERA_LAT}&longitude={KALDERA_LON}"
               f"&daily={WEATHER_DAILY_VARS}&forecast_days=16&timezone=Asia%2FJakarta")
        with urllib.request.urlopen(url, timeout=8) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        daily = raw.get("daily", {})
        tanggal_list = daily.get("time", [])
        hujan_list = daily.get("precipitation_sum", [])
        suhu_list = daily.get("temperature_2m_max", [])
        return {
            t: {"curah_hujan_mm": h, "suhu_maks": s}
            for t, h, s in zip(tanggal_list, hujan_list, suhu_list)
        }
    except Exception:
        return {}


def _rata_cuaca_klimatologi(bulan: int, hist_dfs: list) -> dict:
    """Fallback kalau tanggal yang diminta di luar jangkauan historis
    MAUPUN di luar 16 hari forecast (mis. n_future=30): pakai rata-rata
    cuaca bulan yang sama dari seluruh histori yang berhasil diambil."""
    if not hist_dfs:
        return {"curah_hujan_mm": 5.0, "suhu_maks": 27.0}  # default iklim tropis pegunungan Toba
    nilai_hujan = [d["curah_hujan_mm"] for d in hist_dfs
                   if d.get("curah_hujan_mm") is not None]
    nilai_suhu = [d["suhu_maks"] for d in hist_dfs
                  if d.get("suhu_maks") is not None]
    return {
        "curah_hujan_mm": float(np.mean(nilai_hujan)) if nilai_hujan else 5.0,
        "suhu_maks": float(np.mean(nilai_suhu)) if nilai_suhu else 27.0
    }


def get_cuaca_tanggal(tgl: date, iklim_fallback_per_bulan: dict = None) -> dict:
    """
    Ambil cuaca (curah hujan & suhu maks) untuk SATU tanggal, dengan urutan
    prioritas sumber:
    1. Sudah lewat / historis -> cache tahunan (ERA5 reanalysis)
    2. Dalam 16 hari ke depan dari hari ini -> forecast API
    3. Lebih dari 16 hari ke depan (mis. n_future=30) -> rata-rata
       klimatologi bulan yang sama dari data historis yang ada, supaya
       tetap ada nilai yang masuk akal (bukan 0 atau kosong begitu saja).

    Selain nilai cuaca, hasil juga menyertakan 'sumber' supaya bisa dicek
    berapa persen data yang benar-benar dari API vs yang fallback ke
    klimatologi/default -- lihat hitung_kualitas_data_cuaca().
    """
    hari_ini = date.today()
    hasil = None
    sumber_api = None

    if tgl <= hari_ini:
        cuaca_tahun = get_cuaca_historis_tahun(tgl.year)
        hasil = cuaca_tahun.get(tgl.isoformat())
        sumber_api = 'historis_api'
    else:
        selisih = (tgl - hari_ini).days
        if selisih <= 16:
            forecast = get_cuaca_forecast()
            hasil = forecast.get(tgl.isoformat())
            sumber_api = 'forecast_api'

    if hasil and hasil.get("curah_hujan_mm") is not None and hasil.get("suhu_maks") is not None:
        return {"curah_hujan_mm": float(hasil["curah_hujan_mm"]),
                "suhu_maks": float(hasil["suhu_maks"]),
                "sumber": sumber_api}

    # Fallback klimatologi: pakai rata-rata bulan yang sama dari histori
    # yang tersedia di iklim_fallback_per_bulan (disiapkan sekali di awal
    # endpoint prediksi, bukan fetch ulang per tanggal).
    if iklim_fallback_per_bulan and tgl.month in iklim_fallback_per_bulan:
        fb = dict(iklim_fallback_per_bulan[tgl.month])
        fb['sumber'] = 'klimatologi_fallback'
        return fb
    return {"curah_hujan_mm": 5.0, "suhu_maks": 27.0, "sumber": "default_fallback"}


def hitung_kualitas_data_cuaca(daftar_sumber: list) -> dict:
    """
    Rangkum daftar label 'sumber' (dari get_cuaca_tanggal) jadi persentase,
    supaya bisa dipastikan cuaca yang dipakai model benar-benar dari API
    Open-Meteo, bukan diam-diam jatuh ke angka default konstan terus-menerus
    (yang bikin feature importance-nya rendah bukan karena cuaca tidak
    berpengaruh, tapi karena datanya tidak bervariasi).
    """
    total = len(daftar_sumber)
    if total == 0:
        return {'total_baris': 0, 'persen_data_asli': 0.0, 'rincian': {}}
    rincian = {}
    for s in daftar_sumber:
        rincian[s] = rincian.get(s, 0) + 1
    asli = rincian.get('historis_api', 0) + rincian.get('forecast_api', 0)
    return {
        'total_baris': total,
        'persen_data_asli': round(100 * asli / total, 1),
        'rincian': {k: {'jumlah': v, 'persen': round(100 * v / total, 1)} for k, v in rincian.items()}
    }


def safe_mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def interpretasi_mape(mape_val: float) -> str:
    if mape_val < 10:
        return "Sangat Baik"
    elif mape_val < 20:
        return "Baik"
    elif mape_val < 50:
        return "Layak"
    return "Buruk"


# ================================================================
# FEATURE ENGINEERING -- VERSI HARIAN (BARU)
# ================================================================
def tambah_fitur_harian(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bangun fitur untuk dataset kunjungan HARIAN.

    Perbedaan utama dari versi bulanan:
    - lag1 & lag7 (bukan cuma lag1/lag2): lag7 menangkap pola mingguan
      (mis. Sabtu selalu lebih ramai dari Selasa), yang tidak ada artinya
      di granularitas bulanan.
    - rolling7/14/30 (di-shift dulu, jadi TIDAK memasukkan hari itu sendiri
      -- menghindari data leakage yang sama seperti kasus rolling3 di versi
      bulanan lama).
    - sin/cos berdasarkan HARI DALAM TAHUN (bukan bulan) untuk musiman
      tahunan yang lebih presisi, ditambah sin/cos HARI DALAM MINGGU untuk
      pola weekday vs weekend.
    - is_puasa / is_pasca_lebaran sekarang BOOLEAN per tanggal eksak
      (lihat cek_fase_ramadan_harian), bukan pecahan per bulan.
    - yoy_ratio: banding dengan tanggal yang sama persis 1 tahun lalu
      (bukan rata-rata sebulan), fallback ke rolling30 kalau histori
      belum cukup panjang (dataset baru mulai jalan).
    """
    df = df.copy()
    df['tanggal'] = pd.to_datetime(df['tanggal'])
    df = df.sort_values('tanggal').drop_duplicates(subset='tanggal').reset_index(drop=True)

    df['bulan'] = df['tanggal'].dt.month
    df['tahun'] = df['tanggal'].dt.year
    df['hari_dalam_minggu'] = df['tanggal'].dt.weekday  # 0=Senin .. 6=Minggu
    df['hari_dalam_tahun'] = df['tanggal'].dt.dayofyear

    # Musiman tahunan (periode ~365.25 hari)
    df['sin_doy'] = np.sin(2 * np.pi * df['hari_dalam_tahun'] / 365.25)
    df['cos_doy'] = np.cos(2 * np.pi * df['hari_dalam_tahun'] / 365.25)

    # Pola mingguan
    df['sin_dow'] = np.sin(2 * np.pi * df['hari_dalam_minggu'] / 7)
    df['cos_dow'] = np.cos(2 * np.pi * df['hari_dalam_minggu'] / 7)

    # Lag & rolling (shift dulu supaya tidak leakage)
    df['lag1'] = df['jumlah'].shift(1)
    df['lag7'] = df['jumlah'].shift(7)
    df['rolling7'] = df['jumlah'].shift(1).rolling(7, min_periods=3).mean()
    df['rolling14'] = df['jumlah'].shift(1).rolling(14, min_periods=5).mean()
    df['rolling30'] = df['jumlah'].shift(1).rolling(30, min_periods=7).mean()

    # Kalender: libur, weekend, peak month -- per tanggal eksak
    kalender_feats = df['tanggal'].apply(
        lambda t: pd.Series(cek_faktor_libur_harian(t.date()))
    )
    df = pd.concat([df, kalender_feats], axis=1)

    # Ramadan / pasca-Lebaran -- per tanggal eksak
    ramadan_feats = df['tanggal'].apply(
        lambda t: pd.Series(cek_fase_ramadan_harian(t.date()))
    )
    df = pd.concat([df, ramadan_feats], axis=1)

    # Cuaca -- curah hujan & suhu maksimum per tanggal eksak (Open-Meteo,
    # historical archive untuk tanggal yang sudah lewat). Kalau API gagal
    # diakses (mis. tidak ada internet saat training), get_cuaca_tanggal
    # otomatis fallback ke nilai default iklim tropis pegunungan Toba --
    # training TIDAK akan gagal/error hanya karena cuaca tidak tersedia.
    # Kolom 'sumber' ikut disimpan (di-rename jadi 'sumber_cuaca') supaya
    # kualitas datanya bisa dicek -- kolom ini SENGAJA tidak dimasukkan ke
    # FEATURE_COLS_HARIAN jadi tidak ikut jadi input model.
    cuaca_feats = df['tanggal'].apply(
        lambda t: pd.Series(get_cuaca_tanggal(t.date()))
    ).rename(columns={'sumber': 'sumber_cuaca'})
    df = pd.concat([df, cuaca_feats], axis=1)

    # YoY: bandingkan dengan tanggal yang sama persis 1 tahun (365 hari) lalu.
    # Dataset harian belum tentu rapat tiap hari di awal (staff baru mulai
    # input), jadi dicari lewat merge tanggal - 365 hari, bukan asumsi
    # posisi baris ke-(i-365) seperti kalau datanya pasti rapat.
    df_lookup = df[['tanggal', 'jumlah']].rename(
        columns={'tanggal': 'tanggal_setahun_lalu', 'jumlah': 'jumlah_setahun_lalu'}
    )
    df['tanggal_setahun_lalu'] = df['tanggal'] - pd.Timedelta(days=365)
    df = df.merge(df_lookup, on='tanggal_setahun_lalu', how='left')
    df.drop(columns=['tanggal_setahun_lalu'], inplace=True)

    # Fallback untuk baris paling awal yang histori-nya belum cukup panjang
    # (lag7 butuh >=7 hari, rolling30 idealnya >=30 hari) -- dipakai fallback
    # berjenjang persis seperti logika di loop prediksi masa depan, supaya
    # baris-baris awal TIDAK perlu dibuang percuma (penting di masa awal
    # transisi ke data harian saat histori masih pendek).
    df['lag7'] = df['lag7'].fillna(df['lag1'])
    df['rolling14'] = df['rolling14'].fillna(df['rolling7'])
    df['rolling30'] = df['rolling30'].fillna(df['rolling14'])

    yoy_ref = df['jumlah_setahun_lalu']
    fallback = df['rolling30']
    ref = yoy_ref.where(yoy_ref.notna() & (yoy_ref != 0), fallback)
    df['yoy_ratio'] = (df['rolling30'] / ref).fillna(1.0)
    df.drop(columns=['jumlah_setahun_lalu'], inplace=True)

    # Hanya lag1 & rolling7 yang jadi syarat minimal (butuh histori >=1 hari
    # dengan >=3 titik untuk rolling7 min_periods) -- baris di bawah itu
    # memang belum punya cukup informasi sama sekali untuk diprediksi.
    df = df.dropna(subset=['lag1', 'rolling7']).reset_index(drop=True)

    # Fitur turunan: hujan lebat (>20mm/hari, ambang BMKG utk kategori
    # "lebat") kemungkinan besar lebih berpengaruh ke keputusan wisatawan
    # berkunjung ke area outdoor/pegunungan seperti Kaldera dibanding
    # angka curah hujan mentah.
    df['is_hujan_lebat'] = (df['curah_hujan_mm'] > 20).astype(int)
    return df


FEATURE_COLS_HARIAN = [
    'hari_dalam_minggu', 'bulan', 'tahun',
    'lag1', 'lag7', 'rolling7', 'rolling14', 'rolling30',
    'sin_doy', 'cos_doy', 'sin_dow', 'cos_dow',
    'is_weekend', 'is_libur_nasional', 'is_peak_day',
    'is_puasa', 'is_pasca_lebaran', 'yoy_ratio',
    'curah_hujan_mm', 'suhu_maks', 'is_hujan_lebat'
]

PARAM_GRID_HARIAN = {
    'n_estimators': [200, 300, 400],
    'max_depth': [6, 10, 14],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt'],
    'bootstrap': [True]
}


# ================================================================
# ENDPOINT PREDIKSI HARIAN (BARU)
# ================================================================
@app.route('/predict/harian', methods=['POST'])
def predict_harian():
    """
    Body JSON yang diharapkan:
    {
      "data": [ {"tanggal": "2025-01-01", "jumlah": 812}, ... ],
      "n_future": 30   # opsional, default 30 hari ke depan
    }
    Kolom breakdown (dewasa/pelajar/balita/mancanegara) SENGAJA tidak
    diminta di sini -- kalau ada, cukup kirim total di 'jumlah' saja,
    supaya tidak terulang masalah data leakage seperti versi bulanan lama.

    Fitur cuaca (curah hujan & suhu maksimum) diambil OTOMATIS dari
    Open-Meteo -- staff/PHP TIDAK perlu kirim data cuaca manual. Lihat
    get_cuaca_tanggal() untuk urutan sumber (historis -> forecast 16 hari
    -> klimatologi bulanan sebagai fallback terakhir).
    """
    try:
        payload = request.get_json()
        if not payload or 'data' not in payload:
            return jsonify({'success': False, 'message': 'Data tidak ditemukan'}), 400

        records = payload['data']
        n_future = int(payload.get('n_future', 30))

        df_raw = pd.DataFrame(records)
        for col in ('tanggal', 'jumlah'):
            if col not in df_raw.columns:
                return jsonify({'success': False, 'message': f'Kolom {col} tidak ditemukan'}), 400

        df_raw['jumlah'] = df_raw['jumlah'].astype(float)
        df_raw = df_raw.dropna(subset=['tanggal', 'jumlah'])

        MIN_HARI = 45
        if len(df_raw) < MIN_HARI:
            return jsonify({
                'success': False,
                'message': (f'Data harian minimal {MIN_HARI} baris supaya lag7/rolling30 '
                            f'punya cukup histori. Saat ini baru {len(df_raw)} baris. '
                            'Sistem akan otomatis lebih akurat seiring staff terus input data.')
            }), 400

        df = tambah_fitur_harian(df_raw)
        if len(df) < 20:
            return jsonify({'success': False, 'message': 'Data valid tersisa terlalu sedikit setelah feature engineering'}), 400

        feature_cols = [c for c in FEATURE_COLS_HARIAN if c in df.columns]
        X = df[feature_cols]
        y = df['jumlah']

        # Walk-forward backtest: uji di 14-30 hari terakhir (tergantung
        # jumlah data), bukan cuma beberapa titik -- test set lebih besar
        # membuat MAPE/RMSE/R2 jauh lebih stabil dibanding versi bulanan
        # yang cuma bisa test 5-6 titik.
        n_test = max(7, min(30, len(df) // 5))
        min_train = len(df) - n_test
        if min_train < 15:
            n_test = max(5, len(df) - 15)
            min_train = len(df) - n_test
        split_idx = min_train

        tscv_splits = min(5, max(2, split_idx // 10))
        tscv = TimeSeriesSplit(n_splits=tscv_splits)
        rf_search = RandomForestRegressor(random_state=42, n_jobs=-1)
        grid_search = GridSearchCV(rf_search, PARAM_GRID_HARIAN, cv=tscv,
                                    scoring='neg_mean_squared_error', n_jobs=-1)
        grid_search.fit(X.iloc[:split_idx], y.iloc[:split_idx])
        best_params = grid_search.best_params_

        # Walk-forward: retrain tiap langkah, prediksi 1 hari berikutnya
        y_pred_test = []
        for i in range(split_idx, len(df)):
            X_tr, y_tr = X.iloc[:i], y.iloc[:i]
            rf_step = RandomForestRegressor(random_state=42, n_jobs=-1, **best_params)
            rf_step.fit(X_tr, y_tr)
            y_pred_test.append(rf_step.predict(X.iloc[[i]])[0])
        y_pred_test = np.array(y_pred_test)
        y_test = y.iloc[split_idx:]

        # Model final: dilatih ulang pakai SEMUA data untuk prediksi masa depan
        best_model = RandomForestRegressor(random_state=42, n_jobs=-1, **best_params)
        best_model.fit(X, y)

        importance = dict(zip(feature_cols, best_model.feature_importances_.round(4).tolist()))

        mape_val = safe_mape(y_test.values, y_pred_test)
        rmse_val = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
        r2_val = float(r2_score(y_test, y_pred_test)) if len(y_test) > 1 else 0.0
        akurasi = 100 - mape_val
        interpretasi = interpretasi_mape(mape_val)

        # Perbandingan test set (harian)
        test_comparison = []
        for idx, (actual, predicted) in enumerate(zip(y_test.values, y_pred_test)):
            row = df.iloc[split_idx + idx]
            err = abs(actual - predicted) / actual * 100 if actual != 0 else 0
            test_comparison.append({
                'tanggal': row['tanggal'].strftime('%Y-%m-%d'),
                'aktual': round(float(actual)),
                'prediksi': round(float(predicted)),
                'error_pct': round(float(err), 2)
            })
        if test_comparison:
            median_err = float(np.median([c['error_pct'] for c in test_comparison]))
            for c in test_comparison:
                c['is_outlier'] = bool(median_err > 0 and c['error_pct'] > 2 * median_err)
        else:
            median_err = None

        # ------------------------------------------------------------
        # Prediksi iteratif untuk n_future hari ke depan
        # ------------------------------------------------------------
        history_df = df[['tanggal', 'jumlah']].copy()
        last_tanggal = df['tanggal'].iloc[-1]

        # Titik mulai prediksi: ambil yang PALING BARU antara "hari setelah
        # data terakhir di dataset" vs "hari ini" (tanggal server). Ini
        # penting supaya sistem tetap terasa real-time -- kalau staff rajin
        # input data harian, last_tanggal akan selalu dekat dengan hari ini
        # jadi hasilnya sama saja. Tapi kalau ada gap (mis. data terakhir
        # yang dipakai training sudah lama, sementara sistem dibuka hari
        # ini), prediksi TIDAK boleh nyangkut mulai dari titik gap tsb
        # (bisa jadi sudah jadi tanggal masa lalu) -- harus tetap maju dari
        # hari ini + 1.
        hari_ini = pd.Timestamp(date.today())
        anchor_tanggal = max(last_tanggal, hari_ini)

        # Tabel klimatologi (rata-rata curah hujan & suhu per bulan) dari
        # histori yang sudah dipakai training -- dipakai sebagai fallback
        # untuk tanggal prediksi yang lebih dari 16 hari ke depan (di luar
        # jangkauan Forecast API), supaya n_future=30 tetap dapat estimasi
        # cuaca yang masuk akal, bukan angka default generik.
        iklim_per_bulan = (
            df.groupby(df['tanggal'].dt.month)[['curah_hujan_mm', 'suhu_maks']]
            .mean()
            .to_dict(orient='index')
        ) if 'curah_hujan_mm' in df.columns else {}

        future_preds = []
        sumber_cuaca_forecast = []
        for i in range(1, n_future + 1):
            next_tanggal = anchor_tanggal + pd.Timedelta(days=i)
            hist = history_df['jumlah'].values

            lag1 = hist[-1]
            lag7 = hist[-7] if len(hist) >= 7 else hist[-1]
            rolling7 = float(np.mean(hist[-7:])) if len(hist) >= 3 else float(np.mean(hist))
            rolling14 = float(np.mean(hist[-14:])) if len(hist) >= 5 else rolling7
            rolling30 = float(np.mean(hist[-30:])) if len(hist) >= 7 else rolling14

            kal = cek_faktor_libur_harian(next_tanggal.date())
            ram = cek_fase_ramadan_harian(next_tanggal.date())
            cuaca = get_cuaca_tanggal(next_tanggal.date(), iklim_per_bulan)

            setahun_lalu = next_tanggal - pd.Timedelta(days=365)
            match = history_df.loc[history_df['tanggal'] == setahun_lalu, 'jumlah']
            yoy_ref = float(match.iloc[0]) if len(match) and match.iloc[0] != 0 else rolling30
            yoy_ratio = rolling30 / yoy_ref if yoy_ref else 1.0

            feat_dict = {
                'hari_dalam_minggu': next_tanggal.weekday(),
                'bulan': next_tanggal.month,
                'tahun': next_tanggal.year,
                'lag1': lag1, 'lag7': lag7,
                'rolling7': rolling7, 'rolling14': rolling14, 'rolling30': rolling30,
                'sin_doy': np.sin(2 * np.pi * next_tanggal.dayofyear / 365.25),
                'cos_doy': np.cos(2 * np.pi * next_tanggal.dayofyear / 365.25),
                'sin_dow': np.sin(2 * np.pi * next_tanggal.weekday() / 7),
                'cos_dow': np.cos(2 * np.pi * next_tanggal.weekday() / 7),
                'is_weekend': kal['is_weekend'],
                'is_libur_nasional': kal['is_libur_nasional'],
                'is_peak_day': kal['is_peak_day'],
                'is_puasa': ram['is_puasa'],
                'is_pasca_lebaran': ram['is_pasca_lebaran'],
                'yoy_ratio': yoy_ratio,
                'curah_hujan_mm': cuaca['curah_hujan_mm'],
                'suhu_maks': cuaca['suhu_maks'],
                'is_hujan_lebat': 1 if cuaca['curah_hujan_mm'] > 20 else 0
            }
            feat = pd.DataFrame([{k: feat_dict[k] for k in feature_cols if k in feat_dict}])
            pred = max(0.0, float(best_model.predict(feat)[0]))

            future_preds.append({
                'tanggal': next_tanggal.strftime('%Y-%m-%d'),
                'prediksi': round(pred),
                'is_weekend': kal['is_weekend'],
                'is_libur_nasional': kal['is_libur_nasional'],
                 'is_peak_day': kal['is_peak_day'],
                'is_puasa': ram['is_puasa'],
                'is_pasca_lebaran': ram['is_pasca_lebaran'],
                'curah_hujan_mm': round(cuaca['curah_hujan_mm'], 1),
                'suhu_maks': round(cuaca['suhu_maks'], 1),
                'sumber_cuaca': cuaca['sumber']
            })
            sumber_cuaca_forecast.append(cuaca['sumber'])
            history_df = pd.concat([
                history_df,
                pd.DataFrame([{'tanggal': next_tanggal, 'jumlah': pred}])
            ], ignore_index=True)

        # Agregasi bulanan dari prediksi harian -- supaya dashboard yang
        # sudah ada (tampilan grafik per bulan) tetap bisa dipakai tanpa
        # ubah tampilan, sekalipun model sekarang jalan di level harian.
        fut_df = pd.DataFrame(future_preds)
        fut_df['periode'] = pd.to_datetime(fut_df['tanggal']).dt.strftime('%b %Y')
        agg_bulanan = (
            fut_df.groupby('periode', sort=False)['prediksi']
            .sum()
            .reset_index()
            .to_dict(orient='records')
        )

        return jsonify({
            'success': True,
            'mode': 'harian',
            'evaluasi': {
                'mape': round(mape_val, 4),
                'rmse': round(rmse_val, 2),
                'r2': round(r2_val, 4),
                'akurasi': round(akurasi, 4),
                'median_error_test': round(median_err, 2) if median_err is not None else None,
                'interpretasi_mape': interpretasi,
                'metode_evaluasi': 'walk-forward backtest (harian)',
                'best_params': best_params,
                'total_data_hari': len(df),
                'data_train': split_idx,
                'data_test': len(df) - split_idx,
                'tanggal_data_terakhir': last_tanggal.strftime('%Y-%m-%d'),
                'tanggal_mulai_prediksi': (anchor_tanggal + pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                'ada_gap_data': bool(hari_ini > last_tanggal + pd.Timedelta(days=1))
            },
            'prediksi_masa_depan_harian': future_preds,
            'prediksi_masa_depan_bulanan': agg_bulanan,
            'perbandingan_test': test_comparison,
            'feature_importance': importance,
            'kualitas_data_cuaca': {
                'data_training': hitung_kualitas_data_cuaca(df['sumber_cuaca'].tolist()),
                'data_forecast': hitung_kualitas_data_cuaca(sumber_cuaca_forecast)
            }
        })

    except Exception as e:
        import traceback
        return jsonify({'success': False, 'message': str(e), 'trace': traceback.format_exc()}), 500


# ================================================================
# ENDPOINT KALENDER LIBUR (untuk referensi frontend)
# ================================================================
@app.route('/kalender-libur', methods=['GET'])
def kalender_libur():
    tahun = int(request.args.get('tahun', date.today().year))
    bulan = int(request.args.get('bulan', date.today().month))
    info = hitung_faktor_libur_bulanan(bulan, tahun)
    libur_tanggal = sorted([
        d.isoformat() for d in get_hari_libur_tahun(tahun)
        if d.month == bulan
    ])
    return jsonify({
        'success': True,
        'tahun': tahun,
        'bulan': bulan,
        'info': info,
        'hari_libur_nasional': libur_tanggal
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)