from __future__ import annotations

import ctypes
import sys
import threading

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


class _StatusEnergia(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def impedir_suspensao():
    """Enquanto o processo viver, o Windows não suspende por inatividade.
    Fechar a tampa continua suspendendo: isso é configuração do Windows."""
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED))


def liberar_suspensao():
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


def na_tomada():
    """True/False, ou None se não der para saber (desktop, outro sistema)."""
    if sys.platform != "win32":
        return None
    status = _StatusEnergia()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    return {0: False, 1: True}.get(status.ACLineStatus & 0xFF)


def bateria_pct():
    if sys.platform != "win32":
        return None
    status = _StatusEnergia()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    pct = status.BatteryLifePercent & 0xFF
    return None if pct == 255 else pct


AVISO_BATERIA = ("[ENERGIA] ATENÇÃO: o notebook está NA BATERIA ({pct}%). A GPU dele fica ~4x mais "
                 "lenta e, se a carga acabar, todas as séries em andamento se perdem. Ligue na tomada.")


def vigiar_tomada(parar, intervalo=60):
    """Avisa no terminal sempre que o notebook sai da tomada."""
    def laco():
        anterior = True
        while not parar.wait(intervalo):
            atual = na_tomada()
            if atual is False and anterior is not False:
                print(AVISO_BATERIA.format(pct=bateria_pct()))
            elif atual is True and anterior is False:
                print("[ENERGIA] notebook de volta na tomada.")
            anterior = atual
    threading.Thread(target=laco, daemon=True, name="vigia_energia").start()
