import json
import os
import threading

try:
    import paho.mqtt.client as mqtt
except ImportError:  # pragma: no cover - allows the server to boot before deps install
    mqtt = None


class MqttService:
    def __init__(self):
        self.enabled = os.environ.get("ULTRON_MQTT_ENABLED", "1") != "0"
        self.host = os.environ.get("ULTRON_MQTT_HOST", "127.0.0.1")
        self.port = int(os.environ.get("ULTRON_MQTT_PORT", "1883"))
        self.username = os.environ.get("ULTRON_MQTT_USERNAME", "")
        self.password = os.environ.get("ULTRON_MQTT_PASSWORD", "")
        self.client_id = os.environ.get("ULTRON_MQTT_CLIENT_ID", "ultron-server")
        self._client = None
        self._handlers = {}
        self._lock = threading.Lock()
        self._started = False

    @property
    def started(self):
        return self._started

    def add_json_handler(self, topic, handler):
        topic = str(topic or "").strip()
        if not topic:
            raise ValueError("MQTT topic is required")
        with self._lock:
            self._handlers[topic] = handler
            client = self._client
        if client is not None:
            client.subscribe(topic)

    def start(self):
        if not self.enabled:
            print("[MQTT] disabled by ULTRON_MQTT_ENABLED=0")
            return False
        if mqtt is None:
            print("[MQTT] paho-mqtt is not installed; RC lease signaling disabled")
            return False
        with self._lock:
            if self._client is not None:
                return self._started

            client = mqtt.Client(client_id=self.client_id)
            if self.username:
                client.username_pw_set(self.username, self.password or None)
            client.on_connect = self._on_connect
            client.on_message = self._on_message
            self._client = client

        try:
            client.connect(self.host, self.port, keepalive=30)
            client.loop_start()
            self._started = True
            print("[MQTT] connected to {}:{}".format(self.host, self.port))
            return True
        except Exception as error:
            print("[MQTT] connect failed: {}".format(error))
            with self._lock:
                self._client = None
            self._started = False
            return False

    def stop(self):
        with self._lock:
            client = self._client
            self._client = None
            self._started = False
        if client is None:
            return
        try:
            client.loop_stop()
            client.disconnect()
        except Exception as error:
            print("[MQTT] disconnect failed: {}".format(error))

    def publish_json(self, topic, payload, qos=0, retain=False):
        with self._lock:
            client = self._client
        if client is None:
            print("[MQTT] publish skipped, client is not connected: {}".format(topic))
            return False
        try:
            text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            client.publish(topic, text, qos=qos, retain=retain)
            print(
                "[MQTT] publish topic={} type={} lease_id={}".format(
                    topic,
                    payload.get("type"),
                    payload.get("lease_id"),
                ),
                flush=True,
            )
            return True
        except Exception as error:
            print("[MQTT] publish failed on {}: {}".format(topic, error))
            return False

    def _on_connect(self, client, userdata, flags, rc, *extra):
        if rc != 0:
            print("[MQTT] broker connection rejected rc={}".format(rc))
            return
        print("[MQTT] broker session ready")
        with self._lock:
            topics = list(self._handlers.keys())
        for topic in topics:
            client.subscribe(topic)

    def _on_message(self, client, userdata, message):
        topic = message.topic
        with self._lock:
            handler = self._handlers.get(topic)
        if handler is None:
            return
        try:
            payload = message.payload.decode("utf-8")
            data = json.loads(payload)
            handler(topic, data)
        except Exception as error:
            print("[MQTT] failed to handle {}: {}".format(topic, error))


mqtt_service = MqttService()
