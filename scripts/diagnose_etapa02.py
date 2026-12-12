"""Diagnóstico das validações finais da Etapa 02.

Mantém um único NeuroPilot FPV aberto e lê comandos de um FIFO:
status, comm, quad, int, quit. SIGINT, SIGTERM e SIGHUP restauram o
repouso e liberam o dispositivo. SIGKILL não pode ser tratado.
"""

from contextlib import closing
from pathlib import Path
import os
import signal
import subprocess
import sys
import threading
import time

from evdev import InputDevice, ecodes as e, list_devices

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neuropilot.virtual_controller import AXES, LOW, HIGH, NAME, VirtualController

GAME_CLASS = "steam_app_691730"
STEAM_PAD = (0x28DE, 0x11FF)
TESTS = {
    "comm": dict(throttle=0.15, seconds=0.5),
    "quad": dict(throttle=1, yaw=0.5, pitch=0.5, roll=0.5, seconds=2),
    "int": dict(throttle=1, yaw=0.5, pitch=0.5, roll=0.5, seconds=2),
}
INTERRUPT_AFTER = 0.7


def log(*parts):
    print(f"[{time.monotonic_ns()}]", *parts, flush=True)


def find(match):
    found = []
    for path in list_devices():
        device = InputDevice(path)
        if match(device):
            found.append(path)
        device.close()
    return found


def neuropilot_nodes():
    return find(lambda d: d.name == NAME)


def steam_pads():
    return find(lambda d: (d.info.vendor, d.info.product) == STEAM_PAD)


def read(path):
    try:
        with closing(InputDevice(path)) as device:
            return {k: device.absinfo(code).value for k, code in AXES.items()}
    except OSError as error:
        return f"indisponível ({error.strerror})"


def snapshot(label, own):
    log(label, "| NeuroPilot", own, read(own),
        "| Steam", {p: read(p) for p in steam_pads()})


def focused_class():
    active = subprocess.check_output(
        ["xprop", "-root", "_NET_ACTIVE_WINDOW"], text=True).split()[-1]
    return subprocess.check_output(["xprop", "-id", active, "WM_CLASS"], text=True)


def run_test(name, controller, own, countdown=5):
    log(f"{name}: contagem de {countdown} s")
    time.sleep(countdown)
    if GAME_CLASS not in focused_class():
        log(f"{name}: ABORTADO, simulador sem foco. Nenhum comando enviado.")
        return
    snapshot(f"{name}: antes", own)
    done = threading.Event()

    def sample():
        while not done.wait(0.25):
            snapshot(f"{name}: durante", own)

    sampler = threading.Thread(target=sample, daemon=True)
    timer = threading.Timer(INTERRUPT_AFTER, os.kill, (os.getpid(), signal.SIGINT))
    sampler.start()
    if name == "int":
        timer.start()
    try:
        controller.pulse(**TESTS[name])
    finally:
        timer.cancel()
        done.set()
        sampler.join()
        time.sleep(0.2)
        snapshot(f"{name}: após restauração", own)


def interrupt(signum, _frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def main(fifo):
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupt)
    if neuropilot_nodes():
        sys.exit(f"Já existe um {NAME}; nada foi criado.")
    throttle_min = HIGH  # ABS_Y medido com o ThrustMaster no mínimo
    assert throttle_min != LOW
    own = None
    try:
        with closing(VirtualController(throttle_min)) as controller:
            time.sleep(1)
            own = controller.ui.device.path
            log("PID", os.getpid())
            snapshot("criado", own)
            while True:
                with open(fifo) as stream:
                    command = stream.read().strip()
                if command == "quit":
                    break
                if command == "status":
                    snapshot("status", own)
                elif command in TESTS:
                    run_test(command, controller, own)
                else:
                    log("comando desconhecido", repr(command))
    except KeyboardInterrupt as error:
        log("interrompido por", error)
    finally:
        time.sleep(0.5)
        log("encerrado | nós NeuroPilot restantes:", neuropilot_nodes(),
            "| Steam", {p: read(p) for p in steam_pads()})


if __name__ == "__main__":
    main(sys.argv[1])
