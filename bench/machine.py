import platform
import subprocess
from importlib.metadata import version

import psutil

PACKAGES = ["torch", "transformers", "onnxruntime", "fastapi", "uvicorn", "locust"]


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if platform.system() == "Linux":
        with open("/proc/cpuinfo") as file:
            for line in file:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def machine_details() -> dict:
    battery = psutil.sensors_battery()
    return {
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "free_ram_gb": round(psutil.virtual_memory().available / 1024**3, 1),
        "os": platform.platform(),
        "plugged_in": battery.power_plugged if battery else None,
        "packages": {name: version(name) for name in PACKAGES},
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
    }
