import math
import os
import random
import time
from datetime import datetime, timedelta, timezone

import requests

API_URL = os.getenv("SIMULATOR_API_URL", "http://127.0.0.1:8000/api/readings")
INTERVAL_SEC = float(os.getenv("SIMULATOR_INTERVAL_SEC", "10"))
DEVICE_ID = os.getenv("SIMULATOR_DEVICE_ID", "VIRTUAL_ESP32_SIMULATOR")
MAC_ADDRESS = "02:00:00:00:00:01"

# India Standard Time offset for realistic local diurnal curves
IST_OFFSET = timezone(timedelta(hours=5, minutes=30))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def mean_revert(
    current: float,
    target: float,
    noise: float,
    low: float,
    high: float,
    pull: float = 0.08,
) -> float:
    """Move gradually toward target with bounded random jitter (prevents unbounded drift)."""
    next_val = current + (target - current) * pull + random.uniform(-noise, noise)
    return clamp(next_val, low, high)


def build_mq135(rs_r0_ratio: float, r0_kohm: float = 10.0) -> dict:
    """Generate internally consistent MQ-135 gas sensor readings from Rs/R0."""
    rs_kohm = round(r0_kohm * rs_r0_ratio, 4)

    # Approximate voltage divider behavior (5V sensor output scaled to 3.3V ESP32 ADC)
    rl_kohm = 10.0
    ao_voltage_v = clamp(5.0 * rl_kohm / (rs_kohm + rl_kohm), 0.2, 4.8)
    adc_pin_voltage_v = clamp(ao_voltage_v * (3.3 / 5.0), 0.1, 3.25)
    adc_raw = int(clamp((adc_pin_voltage_v / 3.3) * 4095, 0, 4095))

    # Empirical power-law approximations around clean indoor/outdoor air (~410-650 ppm CO2)
    co2_ppm = clamp(400.0 + 116.6020682 * (rs_r0_ratio ** -2.769034857), 390.0, 1200.0)
    ammonia_ppm = clamp(102.2 * (rs_r0_ratio ** -2.473), 0.1, 25.0)
    co_ppm = clamp(605.18 * (rs_r0_ratio ** -3.937), 0.1, 20.0)
    alcohol_ppm = clamp(77.255 * (rs_r0_ratio ** -3.18), 0.1, 15.0)
    toluene_ppm = clamp(44.947 * (rs_r0_ratio ** -3.445), 0.05, 10.0)
    acetone_ppm = clamp(34.668 * (rs_r0_ratio ** -3.369), 0.05, 10.0)

    return {
        "adc_raw": adc_raw,
        "adc_pin_voltage_v": round(adc_pin_voltage_v, 4),
        "ao_voltage_v": round(ao_voltage_v, 4),
        "calibrated": True,
        "r0_kohm": round(r0_kohm, 4),
        "rs_kohm": rs_kohm,
        "rs_r0_ratio": round(rs_r0_ratio, 4),
        "co2_ppm": round(co2_ppm, 2),
        "ammonia_ppm": round(ammonia_ppm, 2),
        "carbon_monoxide_ppm": round(co_ppm, 2),
        "alcohol_ppm": round(alcohol_ppm, 2),
        "toluene_ppm": round(toluene_ppm, 2),
        "acetone_ppm": round(acetone_ppm, 2),
    }


def main() -> None:
    start_time = time.monotonic()

    # Initial baseline state (mild winter indoor/outdoor profile)
    temperature = 22.0
    humidity = 58.0
    pressure = 1013.0
    light_lux = 180.0
    rs_r0_ratio = 3.2

    session = requests.Session()
    print(f"Starting {DEVICE_ID} -> {API_URL} every {INTERVAL_SEC}s", flush=True)

    while True:
        now_utc = datetime.now(timezone.utc)
        now_ist = now_utc.astimezone(IST_OFFSET)
        hour_float = now_ist.hour + now_ist.minute / 60.0

        # Smooth 24-hour cycle: coolest ~4:00 AM, warmest ~4:00 PM
        diurnal = math.sin(((hour_float - 10.0) / 24.0) * 2.0 * math.pi)
        # Slow ~6-hour pressure wave so barometric tendency (delta-P) moves naturally
        synoptic = math.sin((time.time() / 21600.0) * 2.0 * math.pi)

        target_temp = 22.0 + 3.5 * diurnal          # ~18.5 C to ~25.5 C
        target_humidity = 60.0 - 10.0 * diurnal     # ~50% to ~70%
        target_pressure = 1013.0 + 3.0 * synoptic   # ~1010 hPa to ~1016 hPa

        # Daylight curve: bright during daytime, dim at night
        daylight = max(0.0, math.sin(((hour_float - 6.0) / 12.0) * math.pi)) if 6.0 <= hour_float <= 18.0 else 0.0
        target_lux = 15.0 + 650.0 * daylight

        temperature = mean_revert(temperature, target_temp, noise=0.12, low=16.0, high=29.0)
        humidity = mean_revert(humidity, target_humidity, noise=0.35, low=35.0, high=82.0)
        pressure = mean_revert(pressure, target_pressure, noise=0.12, low=1004.0, high=1022.0)
        light_lux = mean_revert(light_lux, target_lux, noise=12.0, low=0.0, high=2000.0, pull=0.15)
        rs_r0_ratio = mean_revert(rs_r0_ratio, target=3.2, noise=0.06, low=1.8, high=4.8, pull=0.06)

        # Dry sensor baseline (~4095); dips slightly if humidity is high and pressure falls
        rain_base = 4060 if (humidity < 76.0 or pressure > 1009.0) else 3400
        rain_raw = int(clamp(rain_base + random.randint(-45, 35), 1200, 4095))

        payload = {
            "device_id": DEVICE_ID,
            "mac_address": MAC_ADDRESS,
            "timestamp_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "uptime_ms": int((time.monotonic() - start_time) * 1000),
            "temperature_c": round(temperature, 2),
            "humidity_pct": round(humidity, 2),
            "pressure_hpa": round(pressure, 2),
            "light_lux": round(light_lux, 2),
            "rain_raw": rain_raw,
            "mq135": build_mq135(rs_r0_ratio),
        }

        try:
            resp = session.post(API_URL, json=payload, timeout=5)
            print(
                f"[{payload['timestamp_utc']}] HTTP {resp.status_code} | "
                f"T={payload['temperature_c']}C H={payload['humidity_pct']}% "
                f"P={payload['pressure_hpa']}hPa CO2={payload['mq135']['co2_ppm']}ppm",
                flush=True,
            )
        except requests.RequestException as exc:
            print(f"[{payload['timestamp_utc']}] POST failed: {exc}", flush=True)

        time.sleep(INTERVAL_SEC)


if __name__ == "__main__":
    main()