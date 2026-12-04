"""Who may use the cv MCP server: access tokens, connection rules, network info.

Agents (Antigravity, Claude Code CLI, Copilot, ...) authenticate to
/mcp/projects/<id> with an access token created on the Agent page:

    Authorization: Bearer c1mcp_...        (preferred)
    X-API-Key: c1mcp_...                   (for clients that only allow custom headers)
    ?token=c1mcp_...                       (last resort; redacted from the access log)

Rules
- A valid token works from any device and any Host name, for the projects it is
  scoped to. Tokens are stored only as SHA-256 hashes and shown once.
- Without a token, only an agent on the backend machine itself (loopback
  client address and loopback Host header) may connect, unless "require a
  token on this computer too" is switched on.
- Managing tokens and settings is allowed only from the backend machine
  (loopback), so another device on the network cannot mint its own token.

No address is hard-coded: the Agent page lists the addresses this backend is
reachable at (found from its network interfaces) plus an optional public URL
(tunnel, reverse proxy, DNS name) that the user sets in the UI.
"""
from __future__ import annotations

import hashlib
import ipaddress
import logging
import os
import re
import secrets
import socket
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs

from agent import config as agent_config

log = logging.getLogger(__name__)

TOKEN_PREFIX = "c1mcp_"
_TOKENS_FILE = agent_config.AGENT_STORAGE_DIR / "access_tokens.json"
_SETTINGS_FILE = agent_config.AGENT_STORAGE_DIR / "access_settings.json"
_LOCK = threading.Lock()
_TOKEN_IN_QUERY = re.compile(r"(token=)[^&\s]+")

DEFAULT_SETTINGS: Dict[str, Any] = {
    # Require a token even for an agent on the backend machine.
    "requireTokenLocal": False,
    # Address agents on other devices should use, e.g. https://cv.example.com
    # or http://my-laptop.local:8000. Empty: pick from the detected addresses.
    "publicBaseUrl": "",
}

CLIENTS = ("antigravity", "claude-code-cli", "copilot", "other")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path, default):
    import json

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except Exception:
        log.warning("could not read %s; using defaults", path)
        return default


def _write(path, data) -> None:
    import json

    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ---- settings -----------------------------------------------------------------

def get_settings() -> Dict[str, Any]:
    with _LOCK:
        return {**DEFAULT_SETTINGS, **_read(_SETTINGS_FILE, {})}


def update_settings(changes: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {k: v for k, v in changes.items() if k in DEFAULT_SETTINGS and v is not None}
    if "publicBaseUrl" in allowed:
        url = str(allowed["publicBaseUrl"]).strip().rstrip("/")
        if url and not re.match(r"^https?://[^\s/]+(:\d+)?(/[^\s]*)?$", url):
            raise ValueError("Public URL must look like http(s)://host[:port]")
        allowed["publicBaseUrl"] = url
    if "requireTokenLocal" in allowed:
        allowed["requireTokenLocal"] = bool(allowed["requireTokenLocal"])
    with _LOCK:
        current = {**DEFAULT_SETTINGS, **_read(_SETTINGS_FILE, {})}
        current.update(allowed)
        _write(_SETTINGS_FILE, current)
    return current


# ---- tokens -------------------------------------------------------------------

def _public(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rec.items() if k != "hash"}


def list_tokens() -> List[Dict[str, Any]]:
    with _LOCK:
        return [_public(r) for r in _read(_TOKENS_FILE, [])]


def create_token(name: str, client: str, project_ids: List[str]) -> Dict[str, Any]:
    name = " ".join((name or "").split())[:80] or "Agent"
    client = client if client in CLIENTS else "other"
    projects = sorted({p for p in project_ids if re.match(r"^[A-Za-z0-9_-]+$", p)}) or ["*"]
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    rec = {
        "id": f"tok-{uuid.uuid4().hex[:8]}",
        "name": name,
        "client": client,
        "projects": projects,
        "prefix": token[: len(TOKEN_PREFIX) + 6],
        "hash": _hash(token),
        "createdAtIso": _now_iso(),
        "lastUsedIso": None,
        "lastUsedFrom": None,
    }
    with _LOCK:
        tokens = _read(_TOKENS_FILE, [])
        tokens.append(rec)
        _write(_TOKENS_FILE, tokens)
    return {"token": token, "record": _public(rec)}


def revoke_token(token_id: str) -> bool:
    with _LOCK:
        tokens = _read(_TOKENS_FILE, [])
        kept = [t for t in tokens if t["id"] != token_id]
        if len(kept) == len(tokens):
            return False
        _write(_TOKENS_FILE, kept)
    return True


def _touch(token_id: str, client_ip: str) -> None:
    """Record last use, at most once a minute per token."""
    with _LOCK:
        tokens = _read(_TOKENS_FILE, [])
        for t in tokens:
            if t["id"] != token_id:
                continue
            last = t.get("lastUsedIso")
            if last and t.get("lastUsedFrom") == client_ip:
                try:
                    age = (datetime.now(timezone.utc) - datetime.fromisoformat(last)).total_seconds()
                    if age < 60:
                        return
                except ValueError:
                    pass
            t["lastUsedIso"] = _now_iso()
            t["lastUsedFrom"] = client_ip
            _write(_TOKENS_FILE, tokens)
            return


def find_token(token: str) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    if agent_config.AGENT_MCP_TOKEN and secrets.compare_digest(token, agent_config.AGENT_MCP_TOKEN):
        return {"id": "env", "name": "AGENT_MCP_TOKEN", "client": "other", "projects": ["*"]}
    digest = _hash(token)
    with _LOCK:
        for t in _read(_TOKENS_FILE, []):
            if secrets.compare_digest(t["hash"], digest):
                return t
    return None


# ---- request checks -------------------------------------------------------------

def is_loopback(host: str) -> bool:
    host = (host or "").strip().strip("[]")
    if host in ("localhost", "") or host.endswith(".localhost"):
        return host != ""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_only(host_header: str) -> str:
    host_header = host_header.strip()
    if host_header.startswith("["):
        return host_header[1:].split("]", 1)[0]
    return host_header.rsplit(":", 1)[0] if host_header.count(":") == 1 else host_header


def scope_client_ip(scope: Dict[str, Any]) -> str:
    client = scope.get("client") or ("", 0)
    return str(client[0] or "")


def request_is_local(scope: Dict[str, Any]) -> bool:
    headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
    return is_loopback(scope_client_ip(scope)) and is_loopback(_host_only(headers.get("host", "")))


def token_from_scope(scope: Dict[str, Any]) -> str:
    headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if headers.get("x-api-key"):
        return headers["x-api-key"].strip()
    qs = parse_qs((scope.get("query_string") or b"").decode())
    return (qs.get("token") or [""])[0].strip()


def check_mcp_request(scope: Dict[str, Any], project_id: str) -> tuple[bool, int, str, Optional[Dict[str, Any]]]:
    """(allowed, http_status, message, token_record) for one /mcp request."""
    headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
    origin = headers.get("origin", "")
    token = token_from_scope(scope)
    rec = find_token(token)
    if token and rec is None:
        return False, 401, "This access token is unknown or was revoked. Create a new one on the Agent page.", None
    if rec is not None:
        projects = rec.get("projects") or ["*"]
        if "*" not in projects and project_id not in projects:
            return False, 403, "This access token is not valid for this project.", None
        if rec["id"] != "env":
            _touch(rec["id"], scope_client_ip(scope))
        return True, 200, "", rec
    # No token: only an agent on this machine, reached through a loopback name
    # (this also blocks DNS-rebinding from web pages).
    if origin and not is_loopback(_host_only(re.sub(r"^https?://", "", origin))):
        return False, 403, "Browser origins other than this machine are not allowed.", None
    if request_is_local(scope) and not get_settings()["requireTokenLocal"]:
        return True, 200, "", None
    return False, 401, (
        "An access token is required. Create one on the Agent page (Connect your agent → "
        "Access token) and send it as 'Authorization: Bearer <token>'."
    ), None


class RedactTokenFilter(logging.Filter):
    """Keep ?token=... out of the uvicorn access log."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and record.args:
            record.args = tuple(
                _TOKEN_IN_QUERY.sub(r"\1***", a) if isinstance(a, str) else a for a in record.args
            )
        return True


def install_log_redaction() -> None:
    logging.getLogger("uvicorn.access").addFilter(RedactTokenFilter())


# ---- network ------------------------------------------------------------------

def bind_info() -> Dict[str, Any]:
    host = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.getenv("PORT", "8000") or 8000)
    return {
        "host": host,
        "port": port,
        "allInterfaces": host in ("0.0.0.0", "::", ""),
        "localOnly": is_loopback(host),
    }


_VIRTUAL_IFACES = ("docker", "br-", "veth", "virbr", "vmnet", "vboxnet", "cni", "flannel", "podman", "lxc")


def detected_addresses() -> List[Dict[str, Any]]:
    """IPv4 addresses of this machine's network interfaces (no fixed addresses)."""
    out: List[Dict[str, Any]] = []
    seen = set()
    try:
        import psutil

        stats = psutil.net_if_stats()
        for iface, addrs in psutil.net_if_addrs().items():
            # Container / VM bridges are not reachable from other devices.
            if iface.startswith(_VIRTUAL_IFACES) or (iface in stats and not stats[iface].isup):
                continue
            for a in addrs:
                if a.family != socket.AF_INET or a.address in seen:
                    continue
                ip = ipaddress.ip_address(a.address)
                if ip.is_loopback or ip.is_link_local:
                    continue
                seen.add(a.address)
                kind = "tailscale" if iface.startswith("tailscale") or a.address.startswith("100.") else (
                    "private" if ip.is_private else "public")
                out.append({"address": a.address, "interface": iface, "kind": kind})
    except Exception:  # psutil missing: fall back to the default-route address
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("10.255.255.255", 1))  # no packet is sent
                out.append({"address": s.getsockname()[0], "interface": "default", "kind": "private"})
        except OSError:
            pass
    return out


def base_url_candidates(request_base: str) -> List[Dict[str, Any]]:
    """Base URLs agents can use, best first."""
    info = bind_info()
    port = info["port"]
    settings = get_settings()
    cands: List[Dict[str, Any]] = []

    def add(url: str, label: str, scope: str, reachable: bool) -> None:
        url = url.rstrip("/")
        if url and all(c["url"] != url for c in cands):
            cands.append({"url": url, "label": label, "scope": scope, "reachable": reachable})

    if settings["publicBaseUrl"]:
        add(settings["publicBaseUrl"], "Public URL (set on this page)", "remote", True)
    host = socket.gethostname()
    for a in detected_addresses():
        add(f"http://{a['address']}:{port}", f"{a['interface']} ({a['kind']})", "remote",
            not info["localOnly"])
    if host:
        add(f"http://{host}.local:{port}", "mDNS name (macOS / Linux with Avahi)", "remote",
            not info["localOnly"])
    add(request_base, "Address this page uses", "local" if is_loopback(
        _host_only(re.sub(r"^https?://", "", request_base).split("/")[0])) else "remote", True)
    add(f"http://localhost:{port}", "This computer only", "local", True)
    return cands


def overview(request_base: str, local_request: bool) -> Dict[str, Any]:
    return {
        "canManage": local_request,
        "settings": get_settings(),
        "bind": bind_info(),
        "hostname": socket.gethostname(),
        "baseUrls": base_url_candidates(request_base),
        "tokens": list_tokens(),
        "envTokenSet": bool(agent_config.AGENT_MCP_TOKEN),
        "builtInAuth": "ANTHROPIC_API_KEY" if os.getenv("ANTHROPIC_API_KEY") else "Claude Code login",
    }
