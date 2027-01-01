
"""
AeroTwin - Threshold-Based Alarm System
Generates alerts when sensor readings cross limits.
"""

import math
from datetime import datetime, timezone


ALARM_THRESHOLDS = {
    "temperature": {
        "warning": 800,
        "critical": 900,
        "unit": "°C"
    },
    "pressure": {
        "warning": 15,
        "critical": 20,
        "unit": "bar"
    },
    "vibration": {
        "warning": 5,
        "critical": 8,
        "unit": "mm/s"
    }
}


def check_alarm(sensor, value):
    """Check whether a sensor reading triggers an alarm."""

    if sensor not in ALARM_THRESHOLDS:
        raise ValueError(f"Unknown sensor: {sensor}")

    value = float(value)

    if not math.isfinite(value):
        raise ValueError("Sensor value must be finite.")

    limits = ALARM_THRESHOLDS[sensor]

    if value >= limits["critical"]:
        level = "CRITICAL"
    elif value >= limits["warning"]:
        level = "WARNING"
    else:
        return None

    return {
        "sensor": sensor,
        "value": value,
        "unit": limits["unit"],
        "level": level,
        "message": (
            f"{level}: {sensor} exceeded its "
            f"{'critical' if level == 'CRITICAL' else 'warning'} threshold."
        ),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


def generate_alarms(readings):
    """Generate alarms for all provided sensor readings."""

    alarms = []

    for sensor, value in readings.items():
        alarm = check_alarm(sensor, value)

        if alarm is not None:
            alarms.append(alarm)

    critical_count = sum(
        alarm["level"] == "CRITICAL"
        for alarm in alarms
    )

    warning_count = sum(
        alarm["level"] == "WARNING"
        for alarm in alarms
    )

    return {
        "total_alarms": len(alarms),
        "critical_count": critical_count,
        "warning_count": warning_count,
        "alarms": alarms
    }


if __name__ == "__main__":

    # Temporary demonstration data.
    readings = {
        "temperature": 925,
        "pressure": 16,
        "vibration": 3
    }

    report = generate_alarms(readings)

    print("AEROTWIN ALARM SYSTEM")
    print("=====================")
    print("Total alarms:", report["total_alarms"])
    print("Critical:", report["critical_count"])
    print("Warnings:", report["warning_count"])

    for alarm in report["alarms"]:
        print(alarm["message"])
        print(
            "Reading:",
            alarm["value"],
            alarm["unit"]
        )
