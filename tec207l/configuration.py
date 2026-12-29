"""Selected settings and diagnostics from the SenseFuture ASCII protocol."""
from __future__ import annotations

import re


# Sections 3.5.4 and 3.5.5 list register code 6 as 23400 on both interfaces.
BAUD_RATES = dict(enumerate((4800, 9600, 19200, 38400, 57600, 115200, 23400, 460800)))
BAUD_REGISTERS = {"BOUNDTABLEONE": "UART (TTL) baud", "BOUNDTABLETWO": "RS-485 baud"}
DEVICE_SETTINGS = {**BAUD_REGISTERS, "ADDRESS": "RS-485 address",
                   "FPWM": "PWM output frequency", "CONTMODE": "Channel control mode"}
CHANNEL_SETTINGS = {"SPEED": "Temperature ramp rate", "CHRATIO": "Cooling to heating ratio"}
SETTINGS = {**DEVICE_SETTINGS, **CHANNEL_SETTINGS}
BAUD_LABELS = {code: str(rate) for code, rate in BAUD_RATES.items()}
SETTING_CHOICES = {
    **dict.fromkeys(BAUD_REGISTERS, BAUD_LABELS),
    "FPWM": {0: "0.5 Hz", 1: "1 Hz", 2: "10 Hz", 3: "100 Hz"},
    "CONTMODE": {0: "Independent channels", 1: "CH1 target relative to CH2 temperature",
                 2: "CH2 follows CH1 output", 3: "Relative CH1 target and CH2 follows CH1 output"},
}
ERROR_FLAGS = {0: "Controller temperature limiting output", 1: "Controller overtemperature stopped output",
               4: "CH1 sensor missing", 5: "CH1 outside its temperature thresholds", 6: "CH1 current limit active",
               8: "CH2 sensor missing", 9: "CH2 outside its temperature thresholds", 10: "CH2 current limit active"}


def ramp_rate_limits(firmware: str) -> tuple[int, int]:
    """Return the SPEED register's counts per °C/s and maximum count."""
    match = re.fullmatch(r"[vV]?(\d+)\.(\d+)\.(\d+)", firmware.strip())
    if not match:
        raise ValueError(f"Cannot determine ramp rate units for firmware {firmware!r}")
    version = tuple(map(int, match.groups()))
    return (100, 255) if version <= (4, 2, 2) else (1000, 10000)


def _validate_setting(channel, register, value, firmware):
    if not ((channel == 0 and register in DEVICE_SETTINGS) or
            (channel in (1, 2) and register in CHANNEL_SETTINGS)):
        raise ValueError(f"Unsupported TEC207L setting {register} for channel {channel}")
    if type(value) is not int:
        raise ValueError(f"{register} returned an invalid setting {value!r}")
    if register in SETTING_CHOICES:
        valid = value in SETTING_CHOICES[register]
    elif register == "SPEED":
        _, maximum = ramp_rate_limits(firmware)
        valid = 0 <= value <= maximum
    elif register == "CHRATIO":
        valid = 10 <= value <= 250
    else:
        valid = 0 <= value <= 255
    if not valid:
        raise ValueError(f"{register} value {value} is outside the documented range")


def read_settings(device, firmware: str):
    values, errors = {}, {}
    for channel, registers in ((0, DEVICE_SETTINGS), (1, CHANNEL_SETTINGS), (2, CHANNEL_SETTINGS)):
        for register in registers:
            key = (channel, register)
            try:
                value = device.query(channel, register) if channel else device.general_query(register)
                _validate_setting(channel, register, value, firmware)
                values[key] = value
            except Exception as exc:
                errors[key] = str(exc)
    return {"values": values, "errors": errors}


def _write_baud_setting(device, register: str, code: int) -> int:
    original_baud = device.baudrate
    requested_baud = BAUD_RATES[code]
    errors = []
    original_code = device.general_query(register)
    if original_code == code:
        return code

    if BAUD_RATES.get(original_code) == original_baud:
        # This register may control the active link. Check that the PC adapter can use the new rate.
        try:
            device.set_connection_baudrate(requested_baud)
        finally:
            device.set_connection_baudrate(original_baud)

    try:
        device.general_set(register, code)
    except Exception as exc:
        # A controller that switches immediately may reply at the new rate.
        errors.append(str(exc))

    for baud in dict.fromkeys((original_baud, requested_baud)):
        try:
            if baud != original_baud:
                device.set_connection_baudrate(baud)
            value = device.general_query(register)
        except Exception as exc:
            errors.append(f"{baud} baud: {exc}")
            continue
        if value != code:
            raise RuntimeError(f"{register} read back {value!r} at {baud} baud. Expected code {code}.")
        return value

    try:
        device.set_connection_baudrate(original_baud)
    except Exception as exc:
        errors.append(f"Restoring PC baud: {exc}")
    rates = " or ".join(str(baud) for baud in dict.fromkeys((original_baud, requested_baud)))
    raise RuntimeError(f"Could not verify {register}. Reconnect at {rates} baud. {' '.join(errors)}")


def apply_setting(device, channel: int, register: str, value: int, firmware: str) -> int:
    _validate_setting(channel, register, value, firmware)
    if channel == 0 and any(device.query(ch, "ENABLE") != 0 for ch in (1, 2)):
        raise ValueError("Switch both TEC207L outputs off before writing device-wide settings.")
    if register in BAUD_REGISTERS:
        return _write_baud_setting(device, register, value)

    if channel:
        device.set(channel, register, value)
        actual = device.query(channel, register)
    else:
        device.general_set(register, value)
        actual = device.general_query(register)
    if actual != value:
        raise RuntimeError(f"{register} read back {actual!r}. Expected {value}.")
    return actual


def _format_error_register(value: int) -> str:
    if type(value) is not int or not 0 <= value <= 0xFFFF:
        raise ValueError(f"Invalid error word {value!r}")
    active = [label for bit, label in ERROR_FLAGS.items() if value & (1 << bit)]
    unknown = value & ~sum(1 << bit for bit in ERROR_FLAGS)
    if unknown:
        active.append(f"Additional bits 0x{unknown:04X}")
    return f"0x{value:04X}  " + ", ".join(active or ["No active faults"])


def read_diagnostics(device, channel: int) -> list[tuple[str, str]]:
    if channel not in (1, 2):
        raise ValueError("Select CH1 or CH2 for diagnostics.")
    readings = (
        ("Internal temperature", lambda: f"{device.general_query('SINTERIORTEMP')} °C"),
        ("Controller derating threshold", lambda: f"{device.general_query('OVERTVPT')} °C"),
        ("Fault status", lambda: _format_error_register(device.general_query("ERRORCODE"))),
        (f"CH{channel} setpoint", lambda: f"{device.get_target_temp(channel):.5f} °C"),
        (f"CH{channel} measured temperature", lambda: f"{device.get_actual_temp(channel):.5f} °C"),
        (f"CH{channel} sensor resistance", lambda: f"{device.get_sensor_resistance(channel):g} Ω"),
        (f"CH{channel} output current", lambda: f"{device.get_output_current(channel):g} A"),
        (f"CH{channel} output voltage", lambda: f"{device.get_output_percent(channel):g} % Vin"),
        (f"CH{channel} output limit", lambda: f"{device.get_max_output(channel):g} % Vin"),
    )
    results = []
    for label, read in readings:
        try:
            value = read()
        except Exception as exc:
            value = f"Unavailable ({exc})"
        results.append((label, value))
    return results
