"""Diagnóstico interativo. Execute com o simulador na tela de configuração."""

from contextlib import closing
from pathlib import Path
import sys

from evdev import InputDevice, ecodes
from test_controller import controller_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neuropilot.virtual_controller import AXES, HIGH, LOW, VirtualController


def main():
    input("Na configuração do jogo, segure o throttle físico no mínimo e pressione Enter: ")
    with closing(InputDevice(str(controller_path()))) as device:
        value = device.absinfo(ecodes.ABS_Y).value
    print(f"Throttle físico no mínimo indicado pelo piloto: ABS_Y={value}")
    endpoint = LOW if value < 0 else HIGH
    if abs(value - endpoint) > (HIGH - LOW) * 0.02:
        raise ValueError("Leitura fora dos 2% do extremo. Repita mantendo o mínimo.")
    with closing(VirtualController(endpoint)) as controller:
        reader = controller.ui.device
        if reader is None:
            raise RuntimeError("Linux não disponibilizou a leitura do dispositivo virtual.")
        print(reader.name, reader.path)
        for name, code in AXES.items():
            info = reader.absinfo(code)
            print(name, ecodes.ABS[code], info)
            if (info.min, info.max, info.value) != (LOW, HIGH, controller.rest[name]):
                raise RuntimeError(f"Estado inicial inesperado em {name}.")
        print("Confira a seleção e o throttle mínimo na tela de calibração.")
        print("Informe eixo=valor, separando comandos simultâneos por espaço.")
        print("Exemplo: yaw=0.2 roll=0.2. Digite sair ou use Ctrl+C para encerrar.")
        while True:
            line = input("Comandos: ").strip()
            if line == "sair":
                return
            try:
                values = {}
                for token in line.split():
                    key, val = token.split("=")
                    if key not in AXES or key in values:
                        raise ValueError("Eixo inválido ou repetido.")
                    values[key] = float(val)
                if not values:
                    continue
                raw = {key: controller.raw_value(key, val) for key, val in values.items()}
            except ValueError as error:
                print(error)
                continue
            if input(f"Aplicar {raw} por 1,5 s? Digite sim: ").strip() == "sim":
                controller.pulse(**values)
                print("Pulso concluído. Estado inicial restaurado.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nDiagnóstico encerrado.")
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Diagnóstico interrompido: {error}")
