"""Teste A: throttle 100% por 2 s no NeuroPilot FPV já existente.

Não cria dispositivo. Escreve no nó evdev atual usando o mesmo
VirtualController.pulse/_write; o kernel entrega o evento aos leitores.
"""

from contextlib import closing
import signal

from evdev import InputDevice

import diagnose_etapa02 as d
from neuropilot.virtual_controller import CENTERS, HIGH, VirtualController


def main():
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, d.interrupt)
    nodes = d.neuropilot_nodes()
    if len(nodes) != 1 or len(d.steam_pads()) != 1:
        raise SystemExit(f"Esperado um nó de cada: {nodes} {d.steam_pads()}")
    d.TESTS["a"] = dict(throttle=1, seconds=2)
    with closing(InputDevice(nodes[0])) as device:
        controller = VirtualController.__new__(VirtualController)
        controller.ui = device
        controller.rest = {"throttle": HIGH, **CENTERS}
        d.run_test("a", controller, nodes[0])


if __name__ == "__main__":
    main()
