import json
import os
import socket
import struct
import threading
import time

import cv2
import numpy as np

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None


VIDEO_MAGIC = b"URCF"
VIDEO_VERSION = 1
VIDEO_HEADER = struct.Struct("!4sBIHH")
RC_CLIENT_DEBUG = os.environ.get("ULTRON_RC_CLIENT_DEBUG", "1") == "1"


ROLE_COMMANDS = {
    "superuser": {
        "move_forward",
        "move_backward",
        "turn_left",
        "turn_right",
        "forward_left",
        "forward_right",
        "backward_left",
        "backward_right",
        "stop",
    },
    "user": {
        "move_forward",
        "move_backward",
        "stop",
    },
    "viewer": set(),
}


class RcClient:
    def __init__(self, edge_id, mqtt_host, mqtt_port, video_port):
        self.edge_id = edge_id
        self.mqtt_host = mqtt_host
        self.mqtt_port = int(mqtt_port)
        self.video_port = int(video_port)
        self.client = None
        self.video_socket = None
        self.video_thread = None
        self.running = False
        self.ready = False
        self.status = "RC client idle"
        self.lease_id = None
        self.control_token = None
        self.control_host = None
        self.control_port = None
        self.edge_topic = None
        self.rc_id = None
        self.rc_status_topic = None
        self.allowed_commands = set()
        self.sequence = 0
        self.frame_lock = threading.Lock()
        self.latest_bgr_frame = None
        self.latest_frame_at = 0.0
        self.state_lock = threading.Lock()

    def start(self, access):
        self.stop()
        access = access or {}
        self.lease_id = access.get("lease_id")
        self.control_token = access.get("control_token")
        self.edge_topic = access.get("mqtt_topic")
        self.rc_id = access.get("rc_id") or "rc-01"
        self.rc_status_topic = "ultron/rc/{}/status".format(self.rc_id)
        self.control_host = access.get("control_host")
        self.control_port = access.get("control_port")
        self.allowed_commands = set(
            access.get("allowed_commands")
            or ROLE_COMMANDS.get(str(access.get("role") or "").lower(), set())
        )
        if not self.lease_id:
            self.status = "RC lease was not issued"
            return

        self.running = True
        self.ready = bool(self.control_host and self.control_port)
        self.status = "Waiting for RC ready"
        self._start_video_receiver()
        self._start_mqtt()
        if self.ready:
            self.status = "RC ready at {}:{}".format(
                self.control_host,
                self.control_port,
            )

    def update_access(self, access):
        access = access or {}
        if access.get("lease_id") and access.get("lease_id") != self.lease_id:
            self.start(access)
            return
        with self.state_lock:
            if access.get("control_token"):
                self.control_token = access.get("control_token")
            if access.get("rc_id") and access.get("rc_id") != self.rc_id:
                self.rc_id = access.get("rc_id")
                self.rc_status_topic = "ultron/rc/{}/status".format(self.rc_id)
            if access.get("control_host"):
                self.control_host = access.get("control_host")
            if access.get("control_port"):
                self.control_port = int(access.get("control_port"))
            if access.get("allowed_commands"):
                self.allowed_commands = set(access.get("allowed_commands"))

    def stop(self):
        self.running = False
        self.ready = False
        if self.client is not None:
            try:
                self.client.loop_stop()
                self.client.disconnect()
            except Exception:
                pass
            self.client = None
        if self.video_socket is not None:
            try:
                self.video_socket.close()
            except Exception:
                pass
            self.video_socket = None
        self.status = "RC client stopped"

    def send_command(self, command, duration_ms=250):
        if command != "stop" and command not in self.allowed_commands:
            if RC_CLIENT_DEBUG:
                print("[EDGE RC] command not allowed: {}".format(command), flush=True)
            return False
        with self.state_lock:
            host = self.control_host
            port = self.control_port
            token = self.control_token
            lease_id = self.lease_id
        if not self.running or not host or not port or not token or not lease_id:
            if RC_CLIENT_DEBUG:
                print(
                    "[EDGE RC] command skipped command={} running={} host={} port={} token={} lease_id={}".format(
                        command,
                        self.running,
                        host,
                        port,
                        bool(token),
                        lease_id,
                    ),
                    flush=True,
                )
            return False

        self.sequence += 1
        payload = {
            "lease_id": lease_id,
            "token": token,
            "seq": self.sequence,
            "command": command,
            "duration_ms": int(duration_ms),
        }
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.sendto(
                json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                (host, int(port)),
            )
            sock.close()
            if RC_CLIENT_DEBUG:
                print(
                    "[EDGE RC] sent command={} to {}:{} lease_id={}".format(
                        command,
                        host,
                        port,
                        lease_id,
                    ),
                    flush=True,
                )
            return True
        except Exception as error:
            self.status = "RC command send failed: {}".format(error)
            print("[EDGE RC] {}".format(self.status), flush=True)
            return False

    def latest_frame(self):
        with self.frame_lock:
            if self.latest_bgr_frame is None:
                return None, 0.0
            return self.latest_bgr_frame.copy(), time.monotonic() - self.latest_frame_at

    def get_status(self):
        return self.status

    def _start_mqtt(self):
        if mqtt is None:
            self.status = "paho-mqtt is not installed"
            return
        if not self.edge_topic and not self.rc_status_topic:
            self.status = "No MQTT topic for RC"
            return
        client = mqtt.Client(client_id="{}-rc-client".format(self.edge_id))
        client.on_connect = self._on_mqtt_connect
        client.on_message = self._on_mqtt_message
        self.client = client
        try:
            client.connect(self.mqtt_host, self.mqtt_port, keepalive=30)
            client.loop_start()
        except Exception as error:
            self.status = "MQTT connect failed: {}".format(error)

    def _on_mqtt_connect(self, client, userdata, flags, rc, *extra):
        if rc != 0:
            self.status = "MQTT rejected rc={}".format(rc)
            return
        topics = []
        if self.edge_topic:
            topics.append(self.edge_topic)
        if self.rc_status_topic and self.rc_status_topic not in topics:
            topics.append(self.rc_status_topic)
        for topic in topics:
            client.subscribe(topic)
        self.status = "Subscribed RC topics {}".format(", ".join(topics))
        if RC_CLIENT_DEBUG:
            print("[EDGE RC] {}".format(self.status), flush=True)

    def _on_mqtt_message(self, client, userdata, message):
        try:
            text = message.payload.decode("utf-8")
            data = json.loads(text)
        except Exception as error:
            if RC_CLIENT_DEBUG:
                print("[EDGE RC] invalid MQTT message: {}".format(error), flush=True)
            return
        if RC_CLIENT_DEBUG:
            print(
                "[EDGE RC] MQTT message topic={} payload={}".format(
                    message.topic,
                    data,
                ),
                flush=True,
            )
        if data.get("lease_id") != self.lease_id:
            if RC_CLIENT_DEBUG:
                print(
                    "[EDGE RC] ignored lease_id got={} expected={}".format(
                        data.get("lease_id"),
                        self.lease_id,
                    ),
                    flush=True,
                )
            return
        msg_type = data.get("type")
        if msg_type == "rc_ready":
            with self.state_lock:
                self.control_host = data.get("control_host")
                self.control_port = int(data.get("control_port") or 0)
                if data.get("control_token"):
                    self.control_token = data.get("control_token")
                if data.get("allowed_commands"):
                    self.allowed_commands = set(data.get("allowed_commands"))
                self.ready = bool(self.control_host and self.control_port)
            self.status = "RC ready at {}:{}".format(
                self.control_host,
                self.control_port,
            )
            if RC_CLIENT_DEBUG:
                print("[EDGE RC] {}".format(self.status), flush=True)
        elif msg_type == "rc_revoked":
            self.ready = False
            self.status = "RC lease revoked: {}".format(data.get("reason"))
            if RC_CLIENT_DEBUG:
                print("[EDGE RC] {}".format(self.status), flush=True)

    def _start_video_receiver(self):
        thread = threading.Thread(target=self._video_receiver_loop, name="rc-video-rx")
        thread.daemon = True
        self.video_thread = thread
        thread.start()

    def _video_receiver_loop(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", self.video_port))
        except Exception as error:
            self.status = "Video UDP bind failed: {}".format(error)
            sock.close()
            return
        sock.settimeout(0.2)
        self.video_socket = sock
        frames = {}
        header_size = VIDEO_HEADER.size

        while self.running:
            try:
                raw, _addr = sock.recvfrom(65535)
            except socket.timeout:
                self._purge_frames(frames)
                continue
            except OSError:
                break

            if len(raw) <= header_size:
                continue
            try:
                magic, version, frame_id, chunk_index, chunk_count = VIDEO_HEADER.unpack(
                    raw[:header_size]
                )
            except struct.error:
                continue
            if magic != VIDEO_MAGIC or version != VIDEO_VERSION:
                continue
            if chunk_count <= 0 or chunk_index >= chunk_count or chunk_count > 256:
                continue

            frame = frames.get(frame_id)
            if frame is None:
                frame = {
                    "created_at": time.monotonic(),
                    "chunks": [None] * chunk_count,
                    "received": 0,
                }
                frames[frame_id] = frame
            if frame["chunks"][chunk_index] is None:
                frame["chunks"][chunk_index] = raw[header_size:]
                frame["received"] += 1

            if frame["received"] == len(frame["chunks"]):
                payload = b"".join(frame["chunks"])
                del frames[frame_id]
                image = np.frombuffer(payload, dtype=np.uint8)
                decoded = cv2.imdecode(image, cv2.IMREAD_COLOR)
                if decoded is not None:
                    with self.frame_lock:
                        self.latest_bgr_frame = decoded
                        self.latest_frame_at = time.monotonic()

            self._purge_frames(frames)

    @staticmethod
    def _purge_frames(frames):
        now = time.monotonic()
        for frame_id, frame in list(frames.items()):
            if now - frame["created_at"] > 0.4:
                del frames[frame_id]
