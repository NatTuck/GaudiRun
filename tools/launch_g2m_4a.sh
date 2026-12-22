#!/usr/bin/env bash
# Phase 4A Group-A (g2m_4a) NUMA-pinned launch & safe pidfile/pgid stop wrapper.
# Enforces:
#   - Pre-flight check via tools/preflight_env_check.py (fail-closed)
#   - Modules 0,1,2,3 ONLY (NEVER touches 4b / Modules 4..7 / :8082)
#   - Explicit NUMA binding: numactl --cpunodebind=0 --membind=0 (CPUs 0-63, node 0)
#   - Exact pidfile/pgid lifecycle management (NEVER pkill -f)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${G2M_4A_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
PIDFILE="${G2M_4A_PIDFILE:-/tmp/g2m_4a_server.pid}"
LOGFILE="${G2M_4A_LOGFILE:-/tmp/g2m_4a_server.log}"
FINGERPRINT="${G2M_4A_FINGERPRINT:-/tmp/g2m_4a_env_fingerprint.json}"
PREFLIGHT_FLAGS="${G2M_PREFLIGHT_FLAGS---allow-peer-idle}"
PREFLIGHT_ARGS=()
if [ -n "$PREFLIGHT_FLAGS" ]; then
    IFS=$' \t' read -r -a PREFLIGHT_ARGS <<< "$PREFLIGHT_FLAGS" || true
fi

usage() {
    echo "Usage:"
    echo "  $0 [--allow-peer-external] start [--allow-peer-external] [-- g2m_server extra args...]"
    echo "  $0 stop"
    echo "  $0 status"
    echo "  $0 [--allow-peer-external] exec [--allow-peer-external] -- <command and args...>"
    exit 2
}

append_preflight_flag() {
    local flag="$1"
    local existing
    for existing in ${PREFLIGHT_ARGS[@]+"${PREFLIGHT_ARGS[@]}"}; do
        if [ "$existing" = "$flag" ]; then
            return 0
        fi
    done
    PREFLIGHT_ARGS+=("$flag")
}

# Parse wrapper-level preflight flags placed before <cmd>
while [ $# -gt 0 ]; do
    case "$1" in
        --allow-peer-external)
            append_preflight_flag "--allow-peer-external"
            shift
            ;;
        *)
            break
            ;;
    esac
done

cmd="${1:-}"
[ -n "$cmd" ] || usage
shift || true

stop_server() {
    if [ ! -f "$PIDFILE" ]; then
        echo "[g2m_4a] no pidfile at $PIDFILE"
        return 0
    fi
    local pid pgid
    pid=$(cat "$PIDFILE" 2>/dev/null || true)
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$PIDFILE"
        echo "[g2m_4a] stale pidfile removed"
        return 0
    fi
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)
    echo "[g2m_4a] stopping pid=$pid pgid=${pgid:-none} (graceful SIGTERM to parent first)"
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null && [ -n "$pgid" ]; then
        echo "[g2m_4a] escalating SIGTERM to pgid=$pgid"
        kill -TERM -- "-$pgid" 2>/dev/null || true
        for _ in $(seq 1 16); do
            if ! kill -0 "$pid" 2>/dev/null; then
                break
            fi
            sleep 0.5
        done
    fi
    if kill -0 "$pid" 2>/dev/null; then
        echo "[g2m_4a] SIGKILL fallback for pgid=${pgid:-$pid}"
        if [ -n "$pgid" ]; then
            kill -KILL -- "-$pgid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
        else
            kill -KILL "$pid" 2>/dev/null || true
        fi
        sleep 1
    fi
    rm -f "$PIDFILE"
    echo "[g2m_4a] stopped cleanly"
}

case "$cmd" in
    stop)
        stop_server
        ;;
    status)
        if [ -f "$PIDFILE" ]; then
            pid=$(cat "$PIDFILE")
            if kill -0 "$pid" 2>/dev/null; then
                cpus=$(awk '/^Cpus_allowed_list:/{print $2}' "/proc/$pid/status" 2>/dev/null || echo "?")
                echo "[g2m_4a] RUNNING pid=$pid cpus=$cpus"
                curl -sS --max-time 2 http://127.0.0.1:8081/health || echo "(health not ready)"
                exit 0
            fi
        fi
        echo "[g2m_4a] STOPPED"
        exit 1
        ;;
    start)
        while [ $# -gt 0 ]; do
            case "$1" in
                --allow-peer-external)
                    append_preflight_flag "--allow-peer-external"
                    shift
                    ;;
                --)
                    shift
                    break
                    ;;
                *)
                    break
                    ;;
            esac
        done
        if [ $# -gt 0 ]; then
            for arg in "$@"; do
                case "$arg" in
                    --allow-peer-external|--allow-peer-external=*)
                        echo "[g2m_4a] ERROR: $arg must appear before '--' (never forwarded to g2m_server)" >&2
                        exit 2
                        ;;
                esac
            done
        fi
        python3 "$SCRIPT_DIR/preflight_env_check.py" --local --group 4a --require-shm-weights ${PREFLIGHT_ARGS[@]+"${PREFLIGHT_ARGS[@]}"} --out "$FINGERPRINT"
        export HABANA_VISIBLE_MODULES="0,1,2,3"
        export G2M_PREFIX_CACHE_MB="${G2M_PREFIX_CACHE_MB:-0}"
        setsid numactl --cpunodebind=0 --membind=0 \
            "$ROOT_DIR/build/g2m_server" \
            --modules 0,1,2,3 \
            --weights /dev/shm/g2m/dsv41_ep8 \
            --ckpt /mnt/dsv41/DeepSeek-V4.1-Flash \
            --engram-meta /dev/shm/g2m/engram_meta.bin \
            --mme-desc "$ROOT_DIR/mme_descs" \
            --scal-cfg "$ROOT_DIR/tools/scal-g2m.json" \
            --host 0.0.0.0 --port 8081 \
            "$@" > "$LOGFILE" 2>&1 < /dev/null &
        pid=$!
        echo "$pid" > "$PIDFILE"
        echo "[g2m_4a] launched pid=$pid log=$LOGFILE (NUMA node 0 / CPUs 0-63)"
        ;;
    exec)
        while [ $# -gt 0 ]; do
            case "$1" in
                --allow-peer-external)
                    append_preflight_flag "--allow-peer-external"
                    shift
                    ;;
                --)
                    shift
                    break
                    ;;
                *)
                    break
                    ;;
            esac
        done
        [ $# -gt 0 ] || usage
        python3 "$SCRIPT_DIR/preflight_env_check.py" --local --group 4a --require-shm-weights ${PREFLIGHT_ARGS[@]+"${PREFLIGHT_ARGS[@]}"} --out "$FINGERPRINT"
        export HABANA_VISIBLE_MODULES="0,1,2,3"
        exec flock -x /tmp/g2m_gaudi4_a.lock numactl --cpunodebind=0 --membind=0 "$@"
        ;;
    *)
        usage
        ;;
esac
