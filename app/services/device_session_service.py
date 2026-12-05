import secrets
import threading
import time


class DeviceSessionStore:
    def __init__(self, ttl_seconds=300.0):
        self.ttl_seconds = float(ttl_seconds)
        if self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._lock = threading.Lock()
        self._sessions = {}

    def _remove_expired(self, now):
        expired = [
            token
            for token, item in self._sessions.items()
            if item["expires_at"] <= now
        ]
        for token in expired:
            self._sessions.pop(token, None)

    def issue(self, device_id, user_id, role, now=None):
        device_id = str(device_id or "").strip()
        user_id = str(user_id or "").strip()
        if not device_id:
            raise ValueError("device_id is required")
        if not user_id:
            raise ValueError("user_id is required")

        current_time = time.monotonic() if now is None else float(now)
        with self._lock:
            self._remove_expired(current_time)
            previous = [
                token
                for token, item in self._sessions.items()
                if item["device_id"] == device_id
            ]
            for token in previous:
                self._sessions.pop(token, None)

            token = secrets.token_urlsafe(32)
            self._sessions[token] = {
                "device_id": device_id,
                "user_id": user_id,
                "role": role,
                "expires_at": current_time + self.ttl_seconds,
            }

        return {
            "session_token": token,
            "expires_in_seconds": self.ttl_seconds,
        }

    def validate(self, device_id, token, now=None):
        device_id = str(device_id or "").strip()
        token = str(token or "").strip()
        if not device_id:
            return {"valid": False, "status": "device_id_missing"}
        if not token:
            return {"valid": False, "status": "session_missing"}

        current_time = time.monotonic() if now is None else float(now)
        with self._lock:
            item = self._sessions.get(token)
            if item is None:
                self._remove_expired(current_time)
                return {"valid": False, "status": "session_invalid"}
            if item["expires_at"] <= current_time:
                self._sessions.pop(token, None)
                return {"valid": False, "status": "session_expired"}
            if item["device_id"] != device_id:
                return {"valid": False, "status": "session_device_mismatch"}

            return {
                "valid": True,
                "status": "session_valid",
                "user_id": item["user_id"],
                "role": item["role"],
                "expires_in_seconds": max(0.0, item["expires_at"] - current_time),
            }

    def refresh(self, device_id, token, now=None):
        device_id = str(device_id or "").strip()
        token = str(token or "").strip()
        if not device_id:
            return {"valid": False, "status": "device_id_missing"}
        if not token:
            return {"valid": False, "status": "session_missing"}

        current_time = time.monotonic() if now is None else float(now)
        with self._lock:
            item = self._sessions.get(token)
            if item is None:
                self._remove_expired(current_time)
                return {"valid": False, "status": "session_invalid"}
            if item["expires_at"] <= current_time:
                self._sessions.pop(token, None)
                return {"valid": False, "status": "session_expired"}
            if item["device_id"] != device_id:
                return {"valid": False, "status": "session_device_mismatch"}

            item["expires_at"] = current_time + self.ttl_seconds
            return {
                "valid": True,
                "status": "session_refreshed",
                "session_token": token,
                "user_id": item["user_id"],
                "role": item["role"],
                "expires_in_seconds": self.ttl_seconds,
            }

    def revoke(self, token):
        token = str(token or "").strip()
        if not token:
            return False
        with self._lock:
            return self._sessions.pop(token, None) is not None


device_sessions = DeviceSessionStore(ttl_seconds=300.0)
