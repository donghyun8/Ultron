import secrets
import threading
import time


class DeviceChallengeStore:
    def __init__(self, ttl_seconds=15.0):
        self.ttl_seconds = float(ttl_seconds)
        if self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._lock = threading.Lock()
        self._challenges = {}

    def _remove_expired(self, now):
        expired = [
            nonce
            for nonce, item in self._challenges.items()
            if item["expires_at"] <= now
        ]
        for nonce in expired:
            self._challenges.pop(nonce, None)

    def issue(self, device_id, now=None):
        device_id = str(device_id or "").strip()
        if not device_id:
            raise ValueError("device_id is required")

        current_time = time.monotonic() if now is None else float(now)
        with self._lock:
            self._remove_expired(current_time)
            previous = [
                nonce
                for nonce, item in self._challenges.items()
                if item["device_id"] == device_id
            ]
            for nonce in previous:
                self._challenges.pop(nonce, None)

            nonce = secrets.token_urlsafe(32)
            self._challenges[nonce] = {
                "device_id": device_id,
                "expires_at": current_time + self.ttl_seconds,
            }

        return {
            "nonce": nonce,
            "expires_in_seconds": self.ttl_seconds,
        }

    def consume(self, device_id, nonce, now=None):
        device_id = str(device_id or "").strip()
        nonce = str(nonce or "").strip()
        if not device_id:
            return {"valid": False, "status": "device_id_missing"}
        if not nonce:
            return {"valid": False, "status": "nonce_missing"}

        current_time = time.monotonic() if now is None else float(now)
        with self._lock:
            item = self._challenges.get(nonce)
            if item is None:
                self._remove_expired(current_time)
                return {"valid": False, "status": "nonce_invalid"}
            if item["expires_at"] <= current_time:
                self._challenges.pop(nonce, None)
                return {"valid": False, "status": "nonce_expired"}
            if item["device_id"] != device_id:
                return {"valid": False, "status": "nonce_device_mismatch"}

            self._challenges.pop(nonce, None)
            return {"valid": True, "status": "nonce_consumed"}


device_challenges = DeviceChallengeStore(ttl_seconds=15.0)
