"""Controle de diagnóstico do FPV Drone Simulator, com pulsos limitados no tempo."""

import math
import time

from evdev import AbsInfo, UInput, ecodes as e

NAME = "NeuroPilot FPV"
LOW, HIGH = -32768, 32767
AXES = {"throttle": e.ABS_Y, "yaw": e.ABS_X, "pitch": e.ABS_RY, "roll": e.ABS_RX}
CENTERS = {"yaw": 120, "pitch": -1, "roll": -557}


class VirtualController:
    def __init__(self, throttle_min_raw):
        if throttle_min_raw not in (LOW, HIGH):
            raise ValueError("Informe o extremo bruto correspondente ao throttle mínimo.")
        self.rest = {"throttle": throttle_min_raw, **CENTERS}
        axes = [(code, AbsInfo(self.rest[key], LOW, HIGH, 0, 0, 0))
                for key, code in AXES.items()]
        # BTN_GAMEPAD identifica a classe de dispositivo. O diagnóstico só escreve eixos.
        self.ui = UInput({e.EV_ABS: axes, e.EV_KEY: [e.BTN_GAMEPAD]}, name=NAME)
        try:
            self._write(self.rest)
        except BaseException:
            self.ui.close()
            raise

    def _write(self, values):
        for key, raw in values.items():
            self.ui.write(e.EV_ABS, AXES[key], raw)
        self.ui.syn()

    def raw_value(self, axis, value):
        if not math.isfinite(value):
            raise ValueError("O valor do eixo deve ser finito.")
        start = self.rest[axis]
        if axis == "throttle":
            end = HIGH if start == LOW else LOW
            return round(start + max(0, min(1, value)) * (end - start))
        # Positivo significa direita em yaw/roll e frente em pitch.
        signed = -value if axis == "pitch" else value
        end = HIGH if signed >= 0 else LOW
        return round(start + min(1, abs(signed)) * (end - start))

    def pulse(self, *, throttle=0, yaw=0, pitch=0, roll=0, seconds=1.5):
        """Envia um único quadro e retorna ao repouso ao expirar o prazo."""
        if not 0 < seconds <= 2:
            raise ValueError("O pulso deve durar até dois segundos.")
        commands = dict(throttle=throttle, yaw=yaw, pitch=pitch, roll=roll)
        values = {key: self.raw_value(key, val) for key, val in commands.items()}
        try:
            self._write(values)
            time.sleep(seconds)
        finally:
            self._write(self.rest)

    def close(self):
        if self.ui.fd >= 0:
            try:
                self._write(self.rest)
            finally:
                self.ui.close()
