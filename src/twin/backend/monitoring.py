
"""
AeroTwin - Sensor Health Monitoring
Monitors turbine temperature, pressure and vibration.
"""

from datetime import datetime, timezone


# Demonstration thresholds.
# Replace these with engineering-approved limits later.
SENSOR_LIMITS = {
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


def evaluate_sensor(name, value):
    """Evaluate one sensor reading."""

    if name not in SENSOR_LIMITS:
        raise ValueError(f"Unknown sensor: {name}")

    value = float(value)

    if not __import__("math").isfinite(value):
        raise ValueError("Sensor value must be finite.")

    limits = SENSOR_LIMITS[name]

    if value >= limits["critical"]:
        status = "CRITICAL"
    elif value >= limits["warning"]:
        status = "WARNING"
    else:
        status = "NORMAL"

    return {
        "sensor": name,
        "value": value,
        "unit": limits["unit"],
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


def monitor_sensors(readings):
    """Monitor multiple sensor readings."""

    results = []

    for name, value in readings.items():
        results.append(evaluate_sensor(name, value))

    statuses = [item["status"] for item in results]

    if "CRITICAL" in statuses:
        overall_health = "CRITICAL"
    elif "WARNING" in statuses:
        overall_health = "WARNING"
    else:
        overall_health = "NORMAL"

    return {
        "overall_health": overall_health,
        "sensor_count": len(results),
        "sensors": results
    }


if __name__ == "__main__":

    # Temporary demonstration sensor readings.
    sample_readings = {
        "temperature": 750,
        "pressure": 16,
        "vibration": 3
    }

    report = monitor_sensors(sample_readings)

    print("AEROTWIN HEALTH MONITOR")
    print("=======================")
    print("Overall health:", report["overall_health"])

    for sensor in report["sensors"]:
        print(
            sensor["sensor"],
            "=", sensor["value"], sensor["unit"],
            "| Status:", sensor["status"]
        )
