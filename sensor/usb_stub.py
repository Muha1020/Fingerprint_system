import subprocess
from .base import BaseSensor


class UsbSensor(BaseSensor):
    """Placeholder for USB fingerprint scanners.

    Linux  : uses libfprint / fprintd (install: sudo apt install fprintd libfprint-2-2)
    Windows: requires the scanner vendor's SDK (DigitalPersona, SecuGen, etc.)

    This stub reports availability and raises a clear error if capture is attempted
    without a working driver. Replace capture() with real SDK calls when ready.
    """

    name = "USB Scanner"

    def __init__(self):
        self._available, self._message = self._probe()

    def _probe(self):
        # Check for fprintd (Linux libfprint stack)
        try:
            result = subprocess.run(
                ["fprintd-list", "--help"],
                capture_output=True, timeout=3,
            )
            if result.returncode == 0:
                return True, "libfprint / fprintd detected"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Check for Windows WBF (Windows Biometric Framework) via PowerShell
        try:
            result = subprocess.run(
                ["powershell", "-Command",
                 "Get-PnpDevice -Class Biometric | Select-Object Status,FriendlyName"],
                capture_output=True, timeout=5,
            )
            if result.returncode == 0 and b"OK" in result.stdout:
                return True, "Windows Biometric Framework device detected (vendor SDK required)"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        return False, (
            "No USB fingerprint scanner detected. "
            "Linux: install libfprint + fprintd. "
            "Windows: install your scanner's vendor SDK."
        )

    @property
    def available(self):
        return self._available

    @property
    def status_message(self):
        return self._message

    def capture(self):
        if not self._available:
            raise RuntimeError(self._message)
        raise NotImplementedError(
            "USB capture is a stub. Implement vendor SDK calls in capture()."
        )
