import argparse
import json
import math
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import cv2

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None


VIDEO_MAGIC = b"URCF"
VIDEO_VERSION = 1
VIDEO_HEADER = struct.Struct("!4sBIHH")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
for module_dir in (str(BASE_DIR), str(PROJECT_DIR)):
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

MOTOR_HAT_ADDR = 0x6F
MOTOR_PORT = 2
SERVO_ADDR = 0x6F
SERVO_CHANNEL = 0
SERVO_FREQ_HZ = 60
SERVO_LEFT_PWM = 340
SERVO_CENTER_PWM = 420
SERVO_RIGHT_PWM = 500


def env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def to_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class RcHardware:
    def __init__(self, simulate=False):
        self.simulate = simulate or os.environ.get("ULTRON_RC_SIMULATE", "0") == "1"
        self.mh = None
        self.motor = None
        self.servo = None
        self.motor_speed = env_int("ULTRON_RC_MOTOR_SPEED", 100)
        if self.simulate:
            print("[RC] hardware simulation mode")
            return

        try:
            from Raspi_MotorHAT import Raspi_MotorHAT, Raspi_DCMotor
            from Raspi_PWM_Servo_Driver import PWM
        except ImportError as error:
            raise RuntimeError(
                "RC motor driver modules were not found. Copy "
                "Raspi_MotorHAT.py and Raspi_PWM_Servo_Driver.py into "
                "~/UltronProject/rc_car or ~/UltronProject. Original error: {}".format(
                    error
                )
            )

        self.Raspi_MotorHAT = Raspi_MotorHAT
        self.Raspi_DCMotor = Raspi_DCMotor
        self.mh = Raspi_MotorHAT(addr=MOTOR_HAT_ADDR)
        self.motor = self.mh.getMotor(MOTOR_PORT)
        self.servo = PWM(SERVO_ADDR)
        self.servo.setPWMFreq(SERVO_FREQ_HZ)
        self.stop()
        print(
            "[RC] hardware ready: MotorHAT=0x{:02X} motor={} servo=0x{:02X}".format(
                MOTOR_HAT_ADDR,
                MOTOR_PORT,
                SERVO_ADDR,
            )
        )

    def _log(self, command):
        if self.simulate:
            print("[RC SIM] {}".format(command), flush=True)

    def go(self):
        self._log("GO")
        if self.simulate:
            return
        self.motor.setSpeed(self.motor_speed)
        self.motor.run(self.Raspi_MotorHAT.FORWARD)

    def back(self):
        self._log("BACK")
        if self.simulate:
            return
        self.motor.setSpeed(self.motor_speed)
        self.motor.run(self.Raspi_MotorHAT.BACKWARD)

    def left(self):
        self._log("LEFT")
        if self.simulate:
            return
        self.servo.setPWM(SERVO_CHANNEL, 0, SERVO_LEFT_PWM)

    def right(self):
        self._log("RIGHT")
        if self.simulate:
            return
        self.servo.setPWM(SERVO_CHANNEL, 0, SERVO_RIGHT_PWM)

    def middle(self):
        self._log("MIDDLE")
        if self.simulate:
            return
        self.servo.setPWM(SERVO_CHANNEL, 0, SERVO_CENTER_PWM)

    def stop(self):
        self._log("STOP")
        if self.simulate:
            return
        self.motor.run(self.Raspi_MotorHAT.RELEASE)
        self.servo.setPWM(SERVO_CHANNEL, 0, SERVO_CENTER_PWM)

    def execute(self, command):
        if command == "move_forward":
            self.middle()
            self.go()
            return True
        if command == "move_backward":
            self.middle()
            self.back()
            return True
        if command == "turn_left":
            self.left()
            return True
        if command == "turn_right":
            self.right()
            return True
        if command == "forward_left":
            self.left()
            self.go()
            return True
        if command == "forward_right":
            self.right()
            self.go()
            return True
        if command == "backward_left":
            self.left()
            self.back()
            return True
        if command == "backward_right":
            self.right()
            self.back()
            return True
        self.stop()
        return False


class CameraSource:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.picam2 = None
        self.capture = None
        self.capture_backend = None
        self.picam2_convert_rgb_to_bgr = (
            os.environ.get("ULTRON_RC_PICAMERA_CONVERT_RGB_TO_BGR", "0") == "1"
        )

    def open(self):
        try:
            from picamera2 import Picamera2

            self.picam2 = Picamera2()
            config = self.picam2.create_video_configuration(
                main={"size": (self.width, self.height), "format": "RGB888"}
            )
            self.picam2.configure(config)
            self.picam2.start()
            print(
                "[RC] Picamera2 video source ready convert_rgb_to_bgr={}".format(
                    self.picam2_convert_rgb_to_bgr
                )
            )
            return
        except Exception as error:
            print("[RC] Picamera2 unavailable, falling back to OpenCV: {}".format(error))

        pipeline = os.environ.get("ULTRON_RC_GSTREAMER_PIPELINE", "").strip()
        if not pipeline:
            fps = max(1, env_int("ULTRON_RC_VIDEO_FPS", 12))
            pipeline = (
                "libcamerasrc ! "
                "video/x-raw,width={width},height={height},framerate={fps}/1 ! "
                "videoconvert ! video/x-raw,format=BGR ! "
                "appsink drop=true max-buffers=1 sync=false"
            ).format(width=self.width, height=self.height, fps=fps)

        self.capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if self.capture.isOpened():
            self.capture_backend = "gstreamer-libcamera"
            print("[RC] GStreamer libcamera video source ready")
            return
        self.capture.release()
        self.capture = None

        build_info = cv2.getBuildInformation()
        if "GStreamer:                   YES" not in build_info:
            print(
                "[RC] OpenCV was built without GStreamer; "
                "libcamerasrc pipeline is unavailable"
            )

        index = env_int("ULTRON_RC_CAMERA_INDEX", 0)
        self.capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        try:
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if not self.capture.isOpened():
            raise RuntimeError("RC camera could not be opened")
        self.capture_backend = "opencv-v4l2"
        print("[RC] OpenCV V4L2 video source ready: index {}".format(index))

    def read(self):
        if self.picam2 is not None:
            frame = self.picam2.capture_array()
            if self.picam2_convert_rgb_to_bgr:
                return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            return frame
        ok, frame = self.capture.read()
        if not ok:
            return None
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        return frame

    def close(self):
        if self.picam2 is not None:
            try:
                self.picam2.stop()
            except Exception:
                pass
            self.picam2 = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None


class RcDaemon:
    def __init__(self, args):
        if mqtt is None:
            raise RuntimeError("paho-mqtt is required. Install requirements-ubuntu2404.txt")
        self.rc_id = args.rc_id
        self.mqtt_host = args.mqtt_host
        self.mqtt_port = args.mqtt_port
        self.lease_topic = args.lease_topic or "ultron/rc/{}/lease".format(self.rc_id)
        self.status_topic = args.status_topic or "ultron/rc/{}/status".format(self.rc_id)
        self.control_port = args.control_port
        self.deadman_seconds = args.deadman_seconds
        self.video_width = args.video_width
        self.video_height = args.video_height
        self.video_fps = args.video_fps
        self.jpeg_quality = args.jpeg_quality
        self.chunk_size = args.chunk_size
        self.mqtt_debug = args.mqtt_debug
        self.control_debug = args.control_debug
        self.hardware = RcHardware(simulate=args.simulate)
        self.client_id = "ultron-{}-{}".format(self.rc_id, os.getpid())
        self.client = mqtt.Client(client_id=self.client_id, clean_session=True)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.on_subscribe = self._on_subscribe
        if self.mqtt_debug:
            self.client.on_log = self._on_log
        self.lock = threading.Lock()
        self.lease = None

    def run(self):
        print(
            "[RC] MQTT connecting host={} port={} client_id={} lease_topic={} status_topic={}".format(
                self.mqtt_host,
                self.mqtt_port,
                self.client_id,
                self.lease_topic,
                self.status_topic,
            ),
            flush=True,
        )
        self.client.connect(self.mqtt_host, self.mqtt_port, keepalive=30)
        self.client.loop_start()
        print("[RC] waiting for leases on {}".format(self.lease_topic))
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("[RC] stopping")
        finally:
            self.stop_current("daemon_stop")
            self.client.loop_stop()
            self.client.disconnect()

    def _on_connect(self, client, userdata, flags, rc, *extra):
        if rc != 0:
            print("[RC] MQTT connection rejected rc={}".format(rc))
            return
        print("[RC] MQTT connected rc={}".format(rc), flush=True)
        result, mid = client.subscribe(self.lease_topic, qos=0)
        print(
            "[RC] MQTT subscribe requested topic={} result={} mid={}".format(
                self.lease_topic,
                result,
                mid,
            ),
            flush=True,
        )

    def _on_disconnect(self, client, userdata, rc, *extra):
        print("[RC] MQTT disconnected rc={}".format(rc), flush=True)

    def _on_subscribe(self, client, userdata, mid, granted_qos, *extra):
        print(
            "[RC] MQTT subscribed mid={} qos={}".format(mid, granted_qos),
            flush=True,
        )

    def _on_log(self, client, userdata, level, buf):
        print("[RC MQTT LOG] {}".format(buf), flush=True)

    def _on_message(self, client, userdata, message):
        raw_payload = message.payload.decode("utf-8", errors="replace")
        print(
            "[RC] MQTT message topic={} payload={}".format(
                message.topic,
                raw_payload,
            ),
            flush=True,
        )
        try:
            data = json.loads(raw_payload)
        except Exception as error:
            print("[RC] invalid MQTT payload: {}".format(error))
            return

        msg_type = data.get("type")
        if data.get("rc_id") not in (None, self.rc_id):
            print("[RC] ignored message for rc_id={}".format(data.get("rc_id")), flush=True)
            return
        try:
            if msg_type == "lease_start":
                self.start_lease(data)
            elif msg_type == "lease_extend":
                self.extend_lease(data)
            elif msg_type == "lease_revoke":
                self.revoke_lease(data)
            else:
                print("[RC] ignored message type={}".format(msg_type), flush=True)
        except Exception as error:
            print("[RC] MQTT handler failed: {}".format(error), flush=True)

    def start_lease(self, data):
        lease_id = str(data.get("lease_id") or "")
        token = str(data.get("control_token") or "")
        edge_host = str(data.get("edge_host") or "")
        edge_video_port = to_int(data.get("edge_video_port"), 0)
        ttl = to_float(data.get("expires_in_seconds"), 0.0)
        if not lease_id or not token or not edge_host or edge_video_port <= 0 or ttl <= 0:
            print("[RC] rejected incomplete lease_start: {}".format(data))
            return

        self.stop_current("new_lease")
        stop_event = threading.Event()
        lease = {
            "lease_id": lease_id,
            "token": token,
            "edge_host": edge_host,
            "edge_video_port": edge_video_port,
            "expires_at": time.monotonic() + ttl,
            "allowed_commands": set(data.get("allowed_commands") or []),
            "stop_event": stop_event,
        }
        with self.lock:
            self.lease = lease

        control_thread = threading.Thread(
            target=self._control_loop,
            args=(lease,),
            name="rc-control",
        )
        video_thread = threading.Thread(
            target=self._video_loop,
            args=(lease,),
            name="rc-video",
        )
        control_thread.daemon = True
        video_thread.daemon = True
        control_thread.start()
        video_thread.start()
        print("[RC] lease started {}".format(lease_id))

    def extend_lease(self, data):
        lease_id = str(data.get("lease_id") or "")
        ttl = to_float(data.get("expires_in_seconds"), 0.0)
        with self.lock:
            if self.lease is None or self.lease["lease_id"] != lease_id or ttl <= 0:
                return
            self.lease["expires_at"] = time.monotonic() + ttl
        print("[RC] lease extended {}".format(lease_id))

    def revoke_lease(self, data):
        lease_id = str(data.get("lease_id") or "")
        with self.lock:
            current = self.lease
        if current is not None and current["lease_id"] == lease_id:
            self.stop_current(data.get("reason") or "revoked")

    def stop_current(self, reason):
        with self.lock:
            lease = self.lease
            self.lease = None
        if lease is not None:
            lease["stop_event"].set()
        self.hardware.stop()
        print("[RC] lease stopped: {}".format(reason))

    def _control_loop(self, lease):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", self.control_port))
        sock.settimeout(0.05)
        control_port = sock.getsockname()[1]
        print("[RC] UDP control listening on 0.0.0.0:{}".format(control_port), flush=True)
        control_host = self._resolve_advertise_host(
            lease["edge_host"],
            lease["edge_video_port"],
        )
        self._publish_ready(lease, control_host, control_port)

        last_command_at = 0.0
        active_motion = False
        try:
            while not lease["stop_event"].is_set():
                now = time.monotonic()
                if now >= lease["expires_at"]:
                    self.stop_current("expired")
                    break

                try:
                    raw, _addr = sock.recvfrom(4096)
                except socket.timeout:
                    raw = None
                except OSError:
                    break

                if raw:
                    if self.control_debug:
                        print(
                            "[RC] UDP packet from {}:{} bytes={}".format(
                                _addr[0],
                                _addr[1],
                                len(raw),
                            ),
                            flush=True,
                        )
                    command = self._parse_control_packet(raw, lease)
                    if command is not None:
                        print("[RC] command {}".format(command), flush=True)
                        active_motion = self.hardware.execute(command)
                        last_command_at = now
                    elif self.control_debug:
                        print("[RC] UDP packet ignored", flush=True)

                if active_motion and now - last_command_at > self.deadman_seconds:
                    self.hardware.stop()
                    active_motion = False
        finally:
            try:
                sock.close()
            except Exception:
                pass
            self.hardware.stop()

    def _parse_control_packet(self, raw, lease):
        try:
            text = raw.decode("utf-8")
            data = json.loads(text)
        except Exception as error:
            if self.control_debug:
                print("[RC] invalid UDP JSON: {}".format(error), flush=True)
            return None
        if data.get("lease_id") != lease["lease_id"]:
            if self.control_debug:
                print(
                    "[RC] lease mismatch got={} expected={}".format(
                        data.get("lease_id"),
                        lease["lease_id"],
                    ),
                    flush=True,
                )
            return None
        if data.get("token") != lease["token"]:
            if self.control_debug:
                print("[RC] token mismatch", flush=True)
            return None
        command = str(data.get("command") or "")
        if command == "stop":
            return command
        if command not in lease["allowed_commands"]:
            if self.control_debug:
                print("[RC] command not allowed {}".format(command), flush=True)
            return None
        return command

    def _video_loop(self, lease):
        camera = CameraSource(self.video_width, self.video_height)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        frame_id = 0
        frame_interval = 1.0 / max(1.0, float(self.video_fps))
        try:
            camera.open()
            next_frame_at = 0.0
            while not lease["stop_event"].is_set():
                now = time.monotonic()
                if now >= lease["expires_at"]:
                    self.stop_current("expired")
                    break
                if now < next_frame_at:
                    time.sleep(min(0.01, next_frame_at - now))
                    continue

                frame = camera.read()
                if frame is None:
                    time.sleep(0.03)
                    continue
                ok, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)],
                )
                if ok:
                    self._send_video_frame(
                        sock,
                        lease["edge_host"],
                        lease["edge_video_port"],
                        frame_id,
                        encoded.tobytes(),
                    )
                    frame_id = (frame_id + 1) & 0xFFFFFFFF
                next_frame_at = time.monotonic() + frame_interval
        except Exception as error:
            print("[RC] video loop error: {}".format(error))
        finally:
            camera.close()
            sock.close()

    def _send_video_frame(self, sock, host, port, frame_id, payload):
        chunk_count = int(math.ceil(float(len(payload)) / float(self.chunk_size)))
        if chunk_count <= 0 or chunk_count > 65535:
            return
        for index in range(chunk_count):
            start = index * self.chunk_size
            chunk = payload[start:start + self.chunk_size]
            header = VIDEO_HEADER.pack(
                VIDEO_MAGIC,
                VIDEO_VERSION,
                frame_id,
                index,
                chunk_count,
            )
            sock.sendto(header + chunk, (host, port))

    def _publish_ready(self, lease, control_host, control_port):
        payload = {
            "type": "rc_ready",
            "rc_id": self.rc_id,
            "lease_id": lease["lease_id"],
            "control_host": control_host,
            "control_port": control_port,
        }
        self.client.publish(
            self.status_topic,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            retain=True,
        )
        print("[RC] ready {}:{} for {}".format(control_host, control_port, lease["lease_id"]))

    def _resolve_advertise_host(self, edge_host, edge_port):
        override = os.environ.get("ULTRON_RC_ADVERTISE_HOST", "").strip()
        if override:
            return override
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect((edge_host, int(edge_port)))
            return probe.getsockname()[0]
        finally:
            probe.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Ultron RC car MQTT/UDP daemon")
    parser.add_argument("--rc-id", default=os.environ.get("ULTRON_RC_ID", "rc-01"))
    parser.add_argument("--mqtt-host", default=os.environ.get("ULTRON_MQTT_HOST", "127.0.0.1"))
    parser.add_argument("--mqtt-port", type=int, default=env_int("ULTRON_MQTT_PORT", 1883))
    parser.add_argument("--lease-topic", default=os.environ.get("ULTRON_RC_LEASE_TOPIC", ""))
    parser.add_argument("--status-topic", default=os.environ.get("ULTRON_RC_STATUS_TOPIC", ""))
    parser.add_argument("--control-port", type=int, default=env_int("ULTRON_RC_CONTROL_PORT", 0))
    parser.add_argument("--deadman-seconds", type=float, default=env_float("ULTRON_RC_DEADMAN_SECONDS", 0.35))
    parser.add_argument("--video-width", type=int, default=env_int("ULTRON_RC_VIDEO_WIDTH", 320))
    parser.add_argument("--video-height", type=int, default=env_int("ULTRON_RC_VIDEO_HEIGHT", 240))
    parser.add_argument("--video-fps", type=float, default=env_float("ULTRON_RC_VIDEO_FPS", 12.0))
    parser.add_argument("--jpeg-quality", type=int, default=env_int("ULTRON_RC_JPEG_QUALITY", 35))
    parser.add_argument("--chunk-size", type=int, default=env_int("ULTRON_RC_UDP_CHUNK_SIZE", 1100))
    parser.add_argument("--mqtt-debug", action="store_true")
    parser.add_argument("--control-debug", action="store_true")
    parser.add_argument("--simulate", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    RcDaemon(parse_args()).run()
