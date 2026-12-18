# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `g2m_server`, `g2m_vision_sidecar`, or any supporting tool, please **do not** open a public GitHub issue with exploit details. Instead, report it privately to the maintainers via GitHub Security Advisories (or private repository contact) with:

- Affected component and commit hash / tag;
- Minimal reproduction steps or proof-of-concept payload;
- Expected vs. actual behavior and impact assessment.

## Production Security Hardening Notes

When deploying `g2m_server` and `g2m_vision_sidecar` in production:

1. **API Authentication (`--api-key`)**:
   - Always pass `--api-key` (or `G2M_API_KEY` via a `0600` systemd `EnvironmentFile`) when binding `--host 0.0.0.0` on any shared network.
   - Note that `/health` and `/metrics` remain unauthenticated for local load-balancer / Prometheus scraping; restrict external access to those endpoints via a reverse proxy or firewall.
2. **HTTP Compression & Zip-Bomb Protection (`--max-decompress-mb`)**:
   - `g2m_server` enforces strict streaming decompression limits on `gzip` and `zstd` request bodies (`--max-decompress-mb`, default `64` MiB) and rejects oversized payloads with HTTP `413` before allocating buffers.
3. **Multimodal SSRF & Media Safety (`tools/vision_sidecar/security.py`)**:
   - Remote image/video URL fetching enforces strict SSRF blocking across loopback (`127.0.0.0/8`, `::1`), RFC 1918 private networks, link-local / cloud metadata endpoints (`169.254.169.254`, `100.100.100.200`), IPv4-mapped IPv6 addresses, and non-HTTP(S) schemes (`file://`, `gopher://`).
   - Literal special multimodal placeholder tokens in user text are rejected with HTTP `400` to prevent prompt/embedding injection.
   - Prefer local Unix Domain Socket transport (`--vision-endpoint unix:///run/g2m/vision.sock`) between `g2m_server` and `g2m_vision_sidecar`, keeping the sidecar bound exclusively to `127.0.0.1` / local UDS.
4. **NVMe Prefix Persistence Integrity (`--prefix-disk-dir`)**:
   - Every NVMe L2 block and checkpoint validates IEEE CRC32 checksums and a 128-bit model fingerprint on load, rejecting corrupt or cross-model artifacts fail-closed.
   - Store `--prefix-disk-dir` on a dedicated private directory (`chmod 700`) owned by the service user.
