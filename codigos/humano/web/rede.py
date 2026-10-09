from __future__ import annotations

import json
import socket
import subprocess
import sys

NOME_REGRA_FIREWALL = "TCC Damas - site 8000"
_VIRTUAIS = ("virtual", "hyper-v", "vmware", "loopback", "wsl", "vpn", "tap-", "bluetooth")
_PERFIL_FIREWALL = {"Public": "Public", "Private": "Private", "DomainAuthenticated": "Domain"}
_ROTULO_PERFIL = {"Public": "Pública", "Private": "Privada", "Domain": "Domínio"}


def _powershell(script, timeout=20):
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                       capture_output=True, text=True, timeout=timeout)
    saida = (r.stdout or "").strip()
    if not saida:
        return []
    dados = json.loads(saida)
    return dados if isinstance(dados, list) else [dados]


def placas():
    """Placas de rede com IPv4: [{nome, descricao, ip, rede, perfil, virtual}].
    `perfil` é o do firewall (Public/Private/Domain); `rede`, o nome que o
    Windows dá à rede (o SSID no Wi-Fi)."""
    if sys.platform != "win32":
        return [{"nome": "", "descricao": "", "ip": ip, "rede": "", "perfil": "", "virtual": False}
                for ip in _ips_genericos()]
    script = (
        "$p = @{}; Get-NetConnectionProfile | ForEach-Object { $p[$_.InterfaceIndex] = $_ };"
        "Get-NetAdapter | Where-Object Status -eq 'Up' | ForEach-Object {"
        "  $a = $_; Get-NetIPAddress -InterfaceIndex $a.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |"
        "  Where-Object { $_.IPAddress -notlike '169.254.*' } | ForEach-Object {"
        "    [pscustomobject]@{nome=$a.Name; descricao=$a.InterfaceDescription; ip=$_.IPAddress;"
        "      rede=$p[$a.ifIndex].Name; perfil=[string]$p[$a.ifIndex].NetworkCategory} } } | ConvertTo-Json -Compress")
    try:
        itens = _powershell(script)
    except Exception:
        return [{"nome": "", "descricao": "", "ip": ip, "rede": "", "perfil": "", "virtual": False}
                for ip in _ips_genericos()]
    saida = []
    for i in itens:
        texto = f"{i.get('nome', '')} {i.get('descricao', '')}".lower()
        saida.append({"nome": i.get("nome") or "", "descricao": i.get("descricao") or "", "ip": i.get("ip"),
                      "rede": i.get("rede") or "", "perfil": _PERFIL_FIREWALL.get(i.get("perfil") or "", ""),
                      "virtual": any(v in texto for v in _VIRTUAIS) or not i.get("rede")})
    return sorted(saida, key=lambda p: (p["virtual"], "wi-fi" in p["nome"].lower(), p["nome"]))


def _ips_genericos():
    ips = set()
    try:
        ips.update(i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def perfis_liberados_no_firewall():
    """Perfis (Public/Private/Domain) em que a regra do site está ativa; None se
    não der para saber (não é Windows ou sem permissão de leitura)."""
    if sys.platform != "win32":
        return None
    try:
        itens = _powershell(f"Get-NetFirewallRule -DisplayName '{NOME_REGRA_FIREWALL}' -ErrorAction SilentlyContinue | "
                            "Where-Object { $_.Enabled -eq 'True' -and $_.Direction -eq 'Inbound' -and $_.Action -eq 'Allow' } | "
                            "ForEach-Object { [pscustomobject]@{perfil=[string]$_.Profile} } | ConvertTo-Json -Compress")
    except Exception:
        return None
    perfis = set()
    for i in itens:
        texto = i.get("perfil") or ""
        if texto == "Any":
            perfis.update(("Public", "Private", "Domain"))
        perfis.update(p.strip() for p in texto.split(",") if p.strip())
    return perfis


def rotulo_perfil(perfil):
    return _ROTULO_PERFIL.get(perfil, perfil or "?")


def comando_regra(perfil, porta=8000):
    return (f'New-NetFirewallRule -DisplayName "{NOME_REGRA_FIREWALL}" -Direction Inbound -Protocol TCP '
            f'-LocalPort {porta} -Action Allow -Profile {perfil}')
