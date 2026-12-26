import ctypes
import platform
import time
from contextlib import contextmanager

import psutil

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


@contextmanager
def keep_awake():
    """Stop Windows from sleeping while idle. Closing the lid still puts it to sleep."""
    if platform.system() != "Windows":
        yield
        return
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        set_state(ES_CONTINUOUS)


def on_battery() -> bool:
    battery = psutil.sensors_battery()
    return battery is not None and battery.power_plugged is False


def wait_for_charger(settle_seconds: int = 30):
    if not on_battery():
        return
    print("Paused: running on battery, plug the laptop in to continue", flush=True)
    while on_battery():
        time.sleep(5)
    print("Charger connected, continuing", flush=True)
    time.sleep(settle_seconds)
