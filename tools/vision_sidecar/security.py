"""SSRF defense, DNS-pinned HTTP/HTTPS fetching, and bounded data-URL decoding.

Hard security invariants (Phase 9A):
  - Rejects all non-http(s) URL schemes (file://, ftp://, gopher://, etc.)
  - Resolves hostnames via getaddrinfo and blocks ALL private, loopback, link-local,
    CGNAT (100.64.0.0/10), cloud metadata (169.254.169.254, 100.100.100.200, fd00:ec2::254),
    multicast, reserved, and unspecified IPv4 / IPv6 / IPv4-mapped-IPv6 addresses.
  - Prevents DNS rebinding by connecting directly to the validated IP while preserving
    HTTP Host header and TLS SNI / certificate hostname verification.
  - Re-validates every HTTP redirect target (max 3 hops).
  - Enforces strict streaming byte limit and socket timeout to prevent OOM / slowloris.
"""
from __future__ import annotations

import base64
import http.client
import io
import ipaddress
import socket
import ssl
import time
import urllib.parse
from typing import Any, Tuple

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_META_V6_NET = ipaddress.ip_network("fd00:ec2::/32")
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_BENCH_NET = ipaddress.ip_network("198.18.0.0/15")


class SecurityError(ValueError):
    """Raised when a URL or payload violates SSRF or size security policy."""


def _check_ip_allowed(ip_str: str) -> None:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError as exc:
        raise SecurityError(f"Invalid IP address: {ip_str!r}") from exc

    # Unwrap IPv4-mapped IPv6, 6to4, and Teredo embedded IPv4 addresses
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            _check_ip_allowed(str(ip.ipv4_mapped))
        if ip.sixtofour is not None:
            _check_ip_allowed(str(ip.sixtofour))
        if ip.teredo is not None:
            _check_ip_allowed(str(ip.teredo[0]))
            _check_ip_allowed(str(ip.teredo[1]))

    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or (isinstance(ip, ipaddress.IPv4Address) and (ip in _CGNAT_NET or ip in _BENCH_NET))
        or (isinstance(ip, ipaddress.IPv6Address) and (
            ip in _META_V6_NET or ip in _NAT64_WELL_KNOWN or ip in _NAT64_LOCAL
        ))
    ):
        raise SecurityError(f"SSRF blocked forbidden IP: {ip}")


def resolve_and_validate_host(host: str, port: int) -> Tuple[str, int]:
    """Resolves host and verifies EVERY returned address is globally routable.
    Returns (validated_ip_str, family).
    """
    if not host:
        raise SecurityError("Empty URL hostname")
    host_l = host.strip().lower()
    if host_l in ("localhost", "localhost.localdomain") or host_l.endswith(".localhost") or host_l.endswith(".internal"):
        raise SecurityError(f"SSRF blocked forbidden hostname: {host!r}")

    # Direct IP literal check first (do NOT catch SecurityError!)
    ip_lit = None
    try:
        ip_lit = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        ip_lit = None
    if ip_lit is not None:
        _check_ip_allowed(str(ip_lit))
        fam = socket.AF_INET6 if isinstance(ip_lit, ipaddress.IPv6Address) else socket.AF_INET
        return str(ip_lit), fam

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SecurityError(f"DNS resolution failed for {host!r}: {exc}") from exc

    if not infos:
        raise SecurityError(f"DNS returned no addresses for {host!r}")

    # Validate EVERY resolved address (fail closed if ANY record points to private/loopback/metadata)
    chosen_ip = ""
    chosen_fam = socket.AF_INET
    for fam, _socktype, _proto, _canon, sockaddr in infos:
        ip_str = sockaddr[0]
        _check_ip_allowed(ip_str)
        if not chosen_ip:
            chosen_ip = ip_str
            chosen_fam = fam
    return chosen_ip, chosen_fam


class _DeadlineRawIO(io.RawIOBase):
    """RawIOBase wrapper enforcing a strict monotonic wall-clock deadline on EVERY recv_into().

    Because http.client reads status lines, response headers, chunk headers, and bodies through
    sock.makefile("rb"), wrapping readinto() guarantees that slowloris trickling at ANY phase
    (headers, chunk-size lines, or body) cannot reset or bypass the total wall-clock timeout.
    """

    def __init__(self, dsock: _DeadlineSocket):
        self._dsock = dsock
        self._released = False

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        return self._dsock.recv_into(b)

    def close(self) -> None:
        if not self._released:
            self._released = True
            self._dsock._release_ref()
        super().close()


class _DeadlineSocket:
    """Ref-counted socket proxy enforcing a strict monotonic wall-clock deadline across send, recv & makefile."""

    def __init__(self, sock: socket.socket, deadline: float):
        self._sock = sock
        self._deadline = deadline
        self._refs = 1
        self._sock_closed = False

    def _release_ref(self) -> None:
        self._refs -= 1
        if self._refs <= 0 and not self._sock_closed:
            self._sock_closed = True
            try:
                self._sock.close()
            except OSError:
                pass

    def _rem(self) -> float:
        rem = self._deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("wall-clock deadline exceeded")
        return rem

    def sendall(self, data: Any, flags: int = 0) -> None:
        mv = memoryview(data)
        total = 0
        n = len(mv)
        while total < n:
            self._sock.settimeout(self._rem())
            sent = self._sock.send(mv[total:], flags)
            if sent <= 0:
                raise OSError("socket connection broken during send")
            total += sent
        if time.monotonic() > self._deadline:
            raise TimeoutError("wall-clock deadline exceeded")

    def send(self, data: Any, flags: int = 0) -> int:
        self._sock.settimeout(self._rem())
        return self._sock.send(data, flags)

    def recv(self, bufsize: int, flags: int = 0) -> bytes:
        self._sock.settimeout(self._rem())
        data = self._sock.recv(bufsize, flags)
        if time.monotonic() > self._deadline:
            raise TimeoutError("wall-clock deadline exceeded")
        return data

    def recv_into(self, buffer: Any, nbytes: int = 0, flags: int = 0) -> int:
        self._sock.settimeout(self._rem())
        n = self._sock.recv_into(buffer, nbytes, flags)
        if time.monotonic() > self._deadline:
            raise TimeoutError("wall-clock deadline exceeded")
        return n

    def makefile(self, mode: str = "r", buffering: int | None = None, **_kwargs: Any) -> Any:
        if "b" in mode and "r" in mode and "w" not in mode:
            self._refs += 1
            raw = _DeadlineRawIO(self)
            if buffering == 0:
                return raw
            bufsz = buffering if (buffering is not None and buffering > 0) else io.DEFAULT_BUFFER_SIZE
            return io.BufferedReader(raw, bufsz)
        return self._sock.makefile(mode, buffering)

    def settimeout(self, timeout: float | None) -> None:
        rem = max(0.001, self._deadline - time.monotonic())
        self._sock.settimeout(min(rem, timeout) if timeout is not None else rem)

    def close(self) -> None:
        self._release_ref()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sock, name)


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, pinned_ip: str, port: int, timeout: float, deadline: float):
        super().__init__(pinned_ip, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip
        self._deadline = deadline

    def connect(self) -> None:
        rem = self._deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("wall-clock deadline exceeded")
        raw_sock = socket.create_connection((self._pinned_ip, self.port), rem)
        self.sock = _DeadlineSocket(raw_sock, self._deadline)  # type: ignore[assignment]


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, pinned_ip: str, sni_host: str, port: int, timeout: float,
                 deadline: float, context: ssl.SSLContext):
        super().__init__(pinned_ip, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip
        self._sni_host = sni_host
        self._deadline = deadline

    def connect(self) -> None:
        rem = self._deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("wall-clock deadline exceeded")
        raw_sock = socket.create_connection((self._pinned_ip, self.port), rem)
        try:
            rem_tls = self._deadline - time.monotonic()
            if rem_tls <= 0.0:
                raise TimeoutError("wall-clock deadline exceeded")
            raw_sock.settimeout(rem_tls)
            tls_sock = self._context.wrap_socket(raw_sock, server_hostname=self._sni_host)
        except Exception:
            try:
                raw_sock.close()
            except OSError:
                pass
            raise
        self.sock = _DeadlineSocket(tls_sock, self._deadline)  # type: ignore[assignment]


def fetch_url_safe(url: str, max_bytes: int = 32 * 1024 * 1024, timeout_s: float = 10.0,
                   max_redirects: int = 3) -> bytes:
    """Fetches an http(s) URL with hard SSRF blocking, DNS pinning, redirect re-validation,
    streaming byte cap, and strict wall-clock total timeout across connect/headers/chunks/body.
    """
    cur_url = url.strip()
    ssl_ctx = ssl.create_default_context()
    deadline = time.monotonic() + max(0.1, float(timeout_s))

    def _remaining() -> float:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise SecurityError(f"Remote fetch exceeded total timeout ({timeout_s:.1f}s)")
        return rem

    for _hop in range(max_redirects + 1):
        rem_t = _remaining()
        try:
            parsed = urllib.parse.urlsplit(cur_url)
        except ValueError as exc:
            raise SecurityError(f"Malformed URL: {exc}") from exc
        scheme = (parsed.scheme or "").lower()
        if scheme not in ("http", "https"):
            raise SecurityError(f"SSRF blocked unsupported URL scheme: {scheme!r}")
        if parsed.username or parsed.password:
            raise SecurityError("URLs with embedded credentials are not allowed")
        host = parsed.hostname or ""
        try:
            raw_port = parsed.port
        except ValueError as exc:
            raise SecurityError(f"Invalid URL port: {exc}") from exc
        port = raw_port if raw_port is not None else (443 if scheme == "https" else 80)
        if port <= 0 or port > 65535:
            raise SecurityError(f"Invalid port: {port}")

        pinned_ip, _fam = resolve_and_validate_host(host, port)
        target_path = parsed.path or "/"
        if parsed.query:
            target_path += "?" + parsed.query
        host_fmt = f"[{host}]" if ":" in host else host
        host_header = host_fmt if (
            (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
        ) else f"{host_fmt}:{port}"

        conn = (
            _PinnedHTTPSConnection(pinned_ip, host, port, rem_t, deadline, ssl_ctx)
            if scheme == "https"
            else _PinnedHTTPConnection(pinned_ip, port, rem_t, deadline)
        )
        resp = None
        try:
            try:
                conn.request("GET", target_path, headers={
                    "Host": host_header,
                    "User-Agent": "g2m-vision-sidecar/1.0",
                    "Accept": "*/*",
                    "Connection": "close",
                })
                resp = conn.getresponse()
            except (TimeoutError, socket.timeout) as exc:
                raise SecurityError(f"Remote fetch timed out ({timeout_s:.1f}s)") from exc
            except (ssl.SSLError, http.client.HTTPException, OSError) as exc:
                raise SecurityError(f"Remote fetch failed: {type(exc).__name__}: {exc}") from exc
            _remaining()
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                if not loc:
                    raise SecurityError(f"HTTP {resp.status} redirect missing Location header")
                cur_url = urllib.parse.urljoin(cur_url, loc)
                continue
            if resp.status != 200:
                raise SecurityError(f"Remote fetch failed with HTTP {resp.status}")

            cl_hdr = resp.getheader("Content-Length")
            if cl_hdr is not None:
                try:
                    cl = int(cl_hdr)
                except ValueError:
                    cl = -1
                if cl > max_bytes:
                    raise SecurityError(f"Remote Content-Length {cl} exceeds limit {max_bytes}")

            chunks: list[bytes] = []
            total = 0
            while True:
                _remaining()
                try:
                    buf = resp.read1(65536)
                except (TimeoutError, socket.timeout) as exc:
                    raise SecurityError(f"Remote fetch exceeded total timeout ({timeout_s:.1f}s)") from exc
                except (ssl.SSLError, http.client.HTTPException, OSError) as exc:
                    raise SecurityError(f"Remote fetch stream failed: {type(exc).__name__}: {exc}") from exc
                if not buf:
                    _remaining()
                    break
                total += len(buf)
                if total > max_bytes:
                    raise SecurityError(f"Remote payload exceeded limit {max_bytes} bytes")
                chunks.append(buf)
            return b"".join(chunks)
        finally:
            if resp is not None:
                resp.close()
            conn.close()

    raise SecurityError(f"Too many redirects (>{max_redirects})")


def decode_media_url(url: str, expected_kind: str, max_bytes: int, timeout_s: float = 10.0) -> bytes:
    """Loads media bytes from either a `data:<kind>/...;base64,...` URI or a safe http(s) URL."""
    if not isinstance(url, str) or not url.strip():
        raise SecurityError("Empty media URL")
    s = url.strip()
    if s.startswith("data:"):
        header, sep, payload = s.partition(",")
        if not sep:
            raise SecurityError("Malformed data URI (missing comma)")
        hdr_l = header.lower()
        if ";base64" not in hdr_l:
            raise SecurityError(f"Only base64 data URIs are supported: {header[:48]!r}")
        if expected_kind and f"data:{expected_kind}/" not in hdr_l and "data:application/octet-stream" not in hdr_l:
            raise SecurityError(f"Unexpected data URI MIME for {expected_kind}: {header[:48]!r}")
        # Fast pre-decode length bound (base64 expands 4/3 + whitespace slack)
        stripped_len = len(payload)
        if stripped_len > (max_bytes * 4 // 3) + 64 * 1024:
            # Exact check after whitespace removal only if near limit
            compact = "".join(payload.split())
            est_bytes = (len(compact) * 3) // 4
            if est_bytes > max_bytes:
                raise SecurityError(f"Base64 payload (~{est_bytes} B) exceeds limit {max_bytes} B")
            payload = compact
        try:
            raw = base64.b64decode(payload, validate=False)
        except Exception as exc:
            raise SecurityError(f"Invalid base64 payload: {exc}") from exc
        if len(raw) > max_bytes:
            raise SecurityError(f"Decoded media size {len(raw)} exceeds limit {max_bytes}")
        if not raw:
            raise SecurityError("Empty decoded media payload")
        return raw

    return fetch_url_safe(s, max_bytes=max_bytes, timeout_s=timeout_s)
