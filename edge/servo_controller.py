import argparse
import os
import time

import serial


DEFAULT_PORT = os.environ.get("ULTRON_PICO_PORT", "/dev/ttyACM0")
DEFAULT_BAUD_RATE = 115200


class ServoController:
    def __init__(self, port=DEFAULT_PORT, baud_rate=DEFAULT_BAUD_RATE, timeout=2.0):
        self.port = port
        self.baud_rate = baud_rate
        self.timeout = timeout
        self.serial = None

    def connect(self):
        self.serial = serial.Serial(
            self.port,
            self.baud_rate,
            timeout=0.2,
            write_timeout=1.0,
        )
        time.sleep(0.2)
        self.serial.reset_input_buffer()

        response = self.send_command("PING")
        if response != "PONG":
            raise RuntimeError("Unexpected Pico response: {}".format(response))

    def close(self):
        if self.serial is not None:
            self.serial.close()
            self.serial = None

    def send_command(self, command):
        if self.serial is None or not self.serial.is_open:
            raise RuntimeError("Pico serial connection is not open")

        self.serial.write((command + "\n").encode("ascii"))
        self.serial.flush()

        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            response = self.serial.readline().decode("ascii", errors="replace").strip()
            if not response:
                continue

            if response.startswith("ERR"):
                raise RuntimeError("Pico rejected command: {}".format(response))

            if response.startswith(("PONG", "OK", "STATUS")):
                return response

        raise TimeoutError("Pico response timed out for command: {}".format(command))

    def ping(self):
        return self.send_command("PING")

    def center(self):
        return self.send_command("CENTER")

    def set_angle(self, angle):
        return self.send_command("ANGLE {:.1f}".format(angle))

    def status(self):
        return self.send_command("STATUS")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def main():
    parser = argparse.ArgumentParser(description="Control the Pico tilt servo")
    parser.add_argument(
        "command",
        choices=("ping", "center", "status", "angle"),
    )
    parser.add_argument("value", nargs="?", type=float)
    parser.add_argument("--port", default=DEFAULT_PORT)
    args = parser.parse_args()

    if args.command == "angle" and args.value is None:
        parser.error("the angle command requires a value")

    with ServoController(port=args.port) as controller:
        if args.command == "ping":
            response = controller.ping()
        elif args.command == "center":
            response = controller.center()
        elif args.command == "status":
            response = controller.status()
        else:
            response = controller.set_angle(args.value)

    print(response)


if __name__ == "__main__":
    main()
