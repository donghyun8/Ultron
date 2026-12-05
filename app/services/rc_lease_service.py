import os
import secrets
import threading
import time

from app.services.mqtt_service import mqtt_service


def _coerce_positive_int(value, default):
    try:
        result = int(value)
    except (TypeError, ValueError):
        return default
    return result if result > 0 else default


def allowed_commands_for_role(role):
    role = str(role or "").lower()
    if role == "superuser":
        return [
            "move_forward",
            "move_backward",
            "turn_left",
            "turn_right",
            "forward_left",
            "forward_right",
            "backward_left",
            "backward_right",
            "stop",
        ]
    if role == "user":
        return ["move_forward", "move_backward", "stop"]
    return []


def allowed_controls_for_role(role):
    role = str(role or "").lower()
    if role == "superuser":
        return ["up", "down", "left", "right", "diagonal", "stop"]
    if role == "user":
        return ["up", "down", "stop"]
    return []


class RcLeaseService:
    def __init__(self):
        self.rc_id = os.environ.get("ULTRON_RC_ID", "rc-01")
        self.default_video_port = _coerce_positive_int(
            os.environ.get("ULTRON_EDGE_RC_VIDEO_PORT"),
            5600,
        )
        self.rc_topic = os.environ.get(
            "ULTRON_RC_LEASE_TOPIC",
            "ultron/rc/{}/lease".format(self.rc_id),
        )
        self.rc_status_topic = os.environ.get(
            "ULTRON_RC_STATUS_TOPIC",
            "ultron/rc/{}/status".format(self.rc_id),
        )
        self.edge_topic_template = os.environ.get(
            "ULTRON_EDGE_RC_TOPIC_TEMPLATE",
            "ultron/edge/{edge_id}/rc",
        )
        self._lock = threading.Lock()
        self._leases_by_session = {}
        self._leases_by_device = {}

    def startup(self):
        mqtt_service.add_json_handler(self.rc_status_topic, self._handle_rc_status)
        mqtt_service.start()

    def shutdown(self):
        mqtt_service.stop()

    def issue(
        self,
        device_id,
        user_id,
        role,
        session_token,
        edge_host,
        edge_video_port=None,
        ttl_seconds=300.0,
    ):
        device_id = str(device_id or "").strip()
        user_id = str(user_id or "").strip()
        role = str(role or "").strip()
        session_token = str(session_token or "").strip()
        edge_host = str(edge_host or "").strip()
        ttl_seconds = float(ttl_seconds or 300.0)
        edge_video_port = _coerce_positive_int(
            edge_video_port,
            self.default_video_port,
        )
        if not device_id or not user_id or not session_token:
            raise ValueError("device_id, user_id, and session_token are required")
        if not edge_host:
            edge_host = "127.0.0.1"

        self.revoke_for_device(device_id, reason="session_replaced")

        now = time.monotonic()
        lease = {
            "lease_id": secrets.token_urlsafe(12),
            "control_token": secrets.token_urlsafe(24),
            "session_token": session_token,
            "device_id": device_id,
            "user_id": user_id,
            "role": role,
            "rc_id": self.rc_id,
            "edge_host": edge_host,
            "edge_video_port": edge_video_port,
            "edge_topic": self.edge_topic_template.format(edge_id=device_id),
            "expires_at": now + ttl_seconds,
            "status": "starting",
            "control_host": None,
            "control_port": None,
        }

        with self._lock:
            self._leases_by_session[session_token] = lease
            self._leases_by_device[device_id] = lease

        print(
            "[RC LEASE] issue lease_id={} edge_id={} rc_id={} edge_video={}:{}".format(
                lease["lease_id"],
                lease["device_id"],
                lease["rc_id"],
                lease["edge_host"],
                lease["edge_video_port"],
            ),
            flush=True,
        )
        self._publish_rc("lease_start", lease)
        return self._public_access(lease, now=now)

    def extend_for_session(self, session_token, ttl_seconds=300.0):
        session_token = str(session_token or "").strip()
        if not session_token:
            return None
        ttl_seconds = float(ttl_seconds or 300.0)
        now = time.monotonic()
        with self._lock:
            lease = self._leases_by_session.get(session_token)
            if lease is None:
                return None
            lease["expires_at"] = now + ttl_seconds

        self._publish_rc("lease_extend", lease)
        if lease.get("status") == "ready":
            self._publish_edge_ready(lease, now=now)
        return self._public_access(lease, now=now)

    def revoke_for_session(self, session_token, reason="logout"):
        session_token = str(session_token or "").strip()
        if not session_token:
            return False
        with self._lock:
            lease = self._leases_by_session.pop(session_token, None)
            if lease is None:
                return False
            self._leases_by_device.pop(lease["device_id"], None)
        self._publish_revoke(lease, reason)
        return True

    def revoke_for_device(self, device_id, reason="replaced"):
        device_id = str(device_id or "").strip()
        if not device_id:
            return False
        with self._lock:
            lease = self._leases_by_device.pop(device_id, None)
            if lease is None:
                return False
            self._leases_by_session.pop(lease["session_token"], None)
        self._publish_revoke(lease, reason)
        return True

    def sweep_expired(self):
        now = time.monotonic()
        expired = []
        with self._lock:
            for token, lease in list(self._leases_by_session.items()):
                if lease["expires_at"] <= now:
                    expired.append(lease)
                    self._leases_by_session.pop(token, None)
                    self._leases_by_device.pop(lease["device_id"], None)
        for lease in expired:
            self._publish_revoke(lease, "expired")
        return len(expired)

    def _handle_rc_status(self, topic, data):
        if not isinstance(data, dict):
            return
        print("[RC LEASE] status topic={} payload={}".format(topic, data), flush=True)
        if data.get("type") != "rc_ready":
            return
        lease_id = str(data.get("lease_id") or "")
        rc_id = str(data.get("rc_id") or self.rc_id)
        if rc_id != self.rc_id or not lease_id:
            return

        now = time.monotonic()
        with self._lock:
            lease = None
            for item in self._leases_by_session.values():
                if item["lease_id"] == lease_id:
                    lease = item
                    break
            if lease is None or lease["expires_at"] <= now:
                return
            lease["status"] = "ready"
            lease["control_host"] = data.get("control_host") or data.get("rc_host")
            lease["control_port"] = int(data.get("control_port") or 0)
            if not lease["control_host"] or lease["control_port"] <= 0:
                print("[RC LEASE] invalid rc_ready payload={}".format(data), flush=True)
                return

        self._publish_edge_ready(lease, now=now)

    def _publish_rc(self, message_type, lease):
        now = time.monotonic()
        payload = {
            "type": message_type,
            "lease_id": lease["lease_id"],
            "rc_id": lease["rc_id"],
            "edge_id": lease["device_id"],
            "edge_host": lease["edge_host"],
            "edge_video_port": lease["edge_video_port"],
            "user_id": lease["user_id"],
            "role": lease["role"],
            "control_token": lease["control_token"],
            "expires_in_seconds": max(0.0, lease["expires_at"] - now),
            "allowed_commands": allowed_commands_for_role(lease["role"]),
        }
        mqtt_service.publish_json(self.rc_topic, payload)

    def _publish_revoke(self, lease, reason):
        payload = {
            "type": "lease_revoke",
            "lease_id": lease["lease_id"],
            "rc_id": lease["rc_id"],
            "reason": reason,
        }
        mqtt_service.publish_json(self.rc_topic, payload)
        mqtt_service.publish_json(
            lease["edge_topic"],
            {
                "type": "rc_revoked",
                "lease_id": lease["lease_id"],
                "rc_id": lease["rc_id"],
                "reason": reason,
            },
            retain=True,
        )

    def _publish_edge_ready(self, lease, now=None):
        now = time.monotonic() if now is None else now
        payload = self._public_access(lease, now=now)
        payload["type"] = "rc_ready"
        print(
            "[RC LEASE] edge ready lease_id={} edge_topic={} control={}:{}".format(
                lease["lease_id"],
                lease["edge_topic"],
                lease.get("control_host"),
                lease.get("control_port"),
            ),
            flush=True,
        )
        mqtt_service.publish_json(lease["edge_topic"], payload, retain=True)

    def _public_access(self, lease, now=None):
        now = time.monotonic() if now is None else now
        return {
            "lease_id": lease["lease_id"],
            "rc_id": lease["rc_id"],
            "status": lease["status"],
            "mqtt_topic": lease["edge_topic"],
            "control_host": lease.get("control_host"),
            "control_port": lease.get("control_port"),
            "control_token": lease["control_token"],
            "video_udp_port": lease["edge_video_port"],
            "expires_in_seconds": max(0.0, lease["expires_at"] - now),
            "allowed_controls": allowed_controls_for_role(lease["role"]),
            "allowed_commands": allowed_commands_for_role(lease["role"]),
        }


rc_leases = RcLeaseService()
