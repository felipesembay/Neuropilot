"""Inspeciona o ThrustMaster e exibe eventos dos eixos no terminal Linux."""

import argparse
import fcntl
from contextlib import closing
from pathlib import Path
import struct
import sys
import time

from evdev import InputDevice, ecodes

NAME = "ThrustMaster XB1 Classic Controller"
# Linux x86_64, <linux/input.h>: _IOW('E', 0xa0, int).
EVIOCSCLOCKID = 0x400445A0


def controller_path():
    matches = []
    for entry in Path("/sys/class/input").glob("event*"):
        if (entry / "device/name").read_text().strip().casefold() == NAME.casefold():
            matches.append(Path("/dev/input") / entry.name)
    if len(matches) != 1:
        raise ValueError(f"Esperado um {NAME}, encontrados {len(matches)}: {matches}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listar", action="store_true", help="mostra limites e posição atual")
    args = parser.parse_args()
    if not args.listar:
        input("Deixe os comandos em repouso e pressione Enter: ")
    with closing(InputDevice(str(controller_path()))) as device:
        if device.name.casefold() != NAME.casefold():
            raise ValueError("O dispositivo mudou durante a identificação.")
        print(f"{device.name} ({device.path})")
        # Configura apenas este descritor. O dispositivo continua disponível ao jogo.
        fcntl.ioctl(device.fd, EVIOCSCLOCKID, struct.pack("i", time.CLOCK_MONOTONIC))
        # A troca de relógio pode invalidar eventos anteriores à medição.
        # Consome a fila inicial antes de consultar a posição de cada eixo.
        while device.read_one() is not None:
            pass
        axes = device.capabilities().get(ecodes.EV_ABS, [])
        if not axes:
            raise ValueError("Dispositivo sem eixos absolutos.")
        position = "atual" if args.listar else "repouso"
        for code, info in axes:
            print(f"{ecodes.ABS[code]} min={info.min} max={info.max} {position}={info.value}")
        if args.listar:
            return
        print("timestamp_monotonico_ns eixo valor", flush=True)
        for event in device.read_loop():
            if event.type == ecodes.EV_SYN and event.code == ecodes.SYN_DROPPED:
                raise ValueError("O kernel reportou perda de eventos. Repita a medição.")
            if event.type == ecodes.EV_ABS:
                timestamp_ns = event.sec * 1_000_000_000 + event.usec * 1_000
                print(timestamp_ns, ecodes.ABS[event.code], event.value, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nLeitura encerrada.")
    except (OSError, ValueError, EOFError) as error:
        sys.exit(f"Diagnóstico interrompido: {error}")
