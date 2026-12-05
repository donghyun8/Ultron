import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
for module_dir in (str(BASE_DIR), str(PROJECT_DIR)):
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

from Raspi_MotorHAT import Raspi_MotorHAT, Raspi_DCMotor
from Raspi_PWM_Servo_Driver import PWM


MOTOR_HAT_ADDR = 0x6F
MOTOR_PORT = 2
SERVO_ADDR = 0x6F
SERVO_CHANNEL = 0
SERVO_FREQ_HZ = 60
MOTOR_SPEED = int(os.environ.get("ULTRON_RC_MOTOR_SPEED", "100"))

SERVO_LEFT_PWM = 340
SERVO_CENTER_PWM = 420
SERVO_RIGHT_PWM = 500


mh = Raspi_MotorHAT(addr=MOTOR_HAT_ADDR)
myMotor = mh.getMotor(MOTOR_PORT)
servo = PWM(SERVO_ADDR)
servo.setPWMFreq(SERVO_FREQ_HZ)


def GO():
    myMotor.setSpeed(MOTOR_SPEED)
    myMotor.run(Raspi_MotorHAT.FORWARD)


def LEFT():
    servo.setPWM(SERVO_CHANNEL, 0, SERVO_LEFT_PWM)


def RIGHT():
    servo.setPWM(SERVO_CHANNEL, 0, SERVO_RIGHT_PWM)


def BACK():
    myMotor.setSpeed(MOTOR_SPEED)
    myMotor.run(Raspi_MotorHAT.BACKWARD)


def STOP():
    myMotor.run(Raspi_MotorHAT.RELEASE)
    servo.setPWM(SERVO_CHANNEL, 0, SERVO_CENTER_PWM)


def MIDDLE():
    servo.setPWM(SERVO_CHANNEL, 0, SERVO_CENTER_PWM)


COMMANDS = {
    "1": ("GO", GO),
    "2": ("LEFT", LEFT),
    "3": ("RIGHT", RIGHT),
    "4": ("BACK", BACK),
    "5": ("STOP", STOP),
    "6": ("MIDDLE", MIDDLE),
}


if __name__ == "__main__":
    print("RC manual hardware test")
    print("1=GO, 2=LEFT, 3=RIGHT, 4=BACK, 5=STOP, 6=MIDDLE, q=quit")
    try:
        STOP()
        while True:
            command = input("command : ").strip().lower()
            if command in ("q", "quit", "exit"):
                break
            item = COMMANDS.get(command)
            if item is None:
                print("unknown command")
                continue
            name, handler = item
            print(name)
            handler()
    finally:
        STOP()
