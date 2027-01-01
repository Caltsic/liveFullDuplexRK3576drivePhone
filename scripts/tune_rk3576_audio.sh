#!/usr/bin/env bash
# Tier 0 audio & network latency tuning for LCSC TaishanPi 3M (RK3576, Debian 12 arm64)
# PipeWire 0.3.65 + WirePlumber 0.4.13 + BlueZ 5.66 (non-root user `lckfb`).
#
# Usage:
#   ./scripts/tune_rk3576_audio.sh --apply          # User-level PipeWire/WirePlumber/A72 tuning (no sudo)
#   ./scripts/tune_rk3576_audio.sh --apply-system   # User-level + system RT group & TCP sysctl (uses sudo)
#   ./scripts/tune_rk3576_audio.sh --status         # Read-only status check
#   ./scripts/tune_rk3576_audio.sh --revert         # Remove user-level tspi-live audio configs

set -euo pipefail

PW_CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/pipewire/pipewire.conf.d"
WP_BT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/wireplumber/bluetooth.lua.d"
PW_UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/pipewire.service.d"

LEGACY_PW_RT_FILE="$PW_CONF_DIR/10-tspi-rt.conf"
PW_CLOCK_FILE="$PW_CONF_DIR/20-tspi-voice-clock.conf"
WP_HFP_FILE="$WP_BT_DIR/51-tspi-hfp.lua"
PW_AFFINITY_FILE="$PW_UNIT_DIR/10-tspi-audio.conf"
SYSCTL_FILE="/etc/sysctl.d/99-tspi-live-audio.conf"

if [[ -z "${XDG_RUNTIME_DIR:-}" && -d "/run/user/$(id -u)" ]]; then
    export XDG_RUNTIME_DIR="/run/user/$(id -u)"
fi

require_non_root() {
    if [[ "$(id -u)" -eq 0 ]]; then
        echo "[tspi-audio] ERROR: Do not run this script as root or via 'sudo'." >&2
        echo "             Run as the target non-root user (e.g. lckfb); '--apply-system' invokes sudo internally." >&2
        exit 1
    fi
}

restart_user_audio() {
    if command -v systemctl >/dev/null 2>&1; then
        echo "[tspi-audio] Reloading user systemd & restarting pipewire + wireplumber..."
        systemctl --user daemon-reload || true
        systemctl --user restart pipewire wireplumber || true
        sleep 1.2
    fi
}

write_user_configs() {
    mkdir -p "$PW_CONF_DIR" "$WP_BT_DIR"
    # Remove any legacy duplicate libpipewire-module-rt drop-in: /usr/share/pipewire/pipewire.conf
    # already loads libpipewire-module-rt with default rt.prio=88 (> Broadcom Wi-Fi dhd_dpc 50).
    rm -f "$LEGACY_PW_RT_FILE"

    cat > "$PW_CLOCK_FILE" <<'EOF'
# Managed by tspi-live (scripts/tune_rk3576_audio.sh)
# Enable native 16 kHz / 48 kHz PipeWire graph rates and disable power-of-two quantum
# rounding so 16 kHz HFP mSBC runs at 15.0 ms (2x 7.5 ms mSBC frames; 720 @ 48 kHz
# scales proportionally to 240 @ 16 kHz).
# NOTE: Do NOT include 24000 here — RK3576 onboard ES8388 hardware PLL does not support
# 24 kHz (ALSA rounds 24000 -> 22050 and faults the sink); keeping [16000 48000] gives
# zero-resampling 16 kHz BT HFP / ES8388 and clean 2x integer 24k->48k ES8388 playback.
context.properties = {
    default.clock.rate          = 48000
    default.clock.allowed-rates = [ 16000 48000 ]
    clock.power-of-two-quantum  = false
    default.clock.quantum       = 720
    default.clock.min-quantum   = 360
    default.clock.max-quantum   = 1440
}
EOF

    cat > "$WP_HFP_FILE" <<'EOF'
-- Managed by tspi-live (scripts/tune_rk3576_audio.sh)
-- Keep Bluetooth HFP mSBC nodes awake (prevent 5 s idle SCO suspend & first-word clipping)
-- and lock balanced 64-tap NEON resampling quality (q=4).
table.insert(bluez_monitor.rules, {
  matches = {
    {
      { "node.name", "matches", "bluez_input.*" },
    },
    {
      { "node.name", "matches", "bluez_output.*" },
    },
  },
  apply_properties = {
    ["session.suspend-timeout-seconds"] = 0,
    ["node.pause-on-idle"]              = false,
    ["resample.quality"]                = 4,
  },
})
EOF

    # On RK3576 (4x Cortex-A53 cpu0-3 + 4x Cortex-A72 cpu4-7), pin PipeWire to A72 big cores
    # (non-root safe via systemd user drop-in; 2.1x-3.5x faster DSP than A53 little cores).
    local ncpus
    ncpus="$(nproc 2>/dev/null || echo 1)"
    if [[ "$ncpus" -ge 8 ]]; then
        mkdir -p "$PW_UNIT_DIR"
        cat > "$PW_AFFINITY_FILE" <<'EOF'
# Managed by tspi-live (scripts/tune_rk3576_audio.sh)
[Service]
CPUAffinity=4-7
EOF
    fi

    echo "[tspi-audio] Wrote:"
    echo "  - $PW_CLOCK_FILE"
    echo "  - $WP_HFP_FILE"
    if [[ -f "$PW_AFFINITY_FILE" ]]; then
        echo "  - $PW_AFFINITY_FILE (Cortex-A72 cpu4-7)"
    fi
}

apply_system_tuning() {
    local target_user
    target_user="$(id -un)"
    if ! id -nG "$target_user" | tr ' ' '\n' | grep -qx "pipewire"; then
        echo "[tspi-audio] Adding $target_user to 'pipewire' group for RT scheduling (limits.d/95-pipewire.conf)..."
        sudo usermod -aG pipewire "$target_user"
        echo "[tspi-audio] NOTE: Re-login or reboot (or run 'sudo systemctl restart user@$(id -u "$target_user").service') so RT limits take effect."
    else
        echo "[tspi-audio] User $target_user is already in 'pipewire' group."
    fi

    echo "[tspi-audio] Disabling net.ipv4.tcp_slow_start_after_idle (persisted in $SYSCTL_FILE)..."
    printf '# Managed by tspi-live\nnet.ipv4.tcp_slow_start_after_idle = 0\n' | sudo tee "$SYSCTL_FILE" >/dev/null
    if [[ -x /usr/sbin/sysctl ]]; then
        sudo /usr/sbin/sysctl -w net.ipv4.tcp_slow_start_after_idle=0 >/dev/null
    elif command -v sysctl >/dev/null 2>&1; then
        sudo sysctl -w net.ipv4.tcp_slow_start_after_idle=0 >/dev/null
    fi
}

print_status() {
    local target_user
    target_user="$(id -un)"
    echo "=== tspi-live RK3576 Audio Tier-0 Status ==="
    echo "User: $target_user | Configured groups: $(id -nG "$target_user")"

    if id -nG "$target_user" | tr ' ' '\n' | grep -qx "pipewire"; then
        local pw_pid rt_lim
        pw_pid="$(pgrep -u "$target_user" -x pipewire | head -n1 || true)"
        rt_lim="unknown"
        if [[ -n "$pw_pid" && -r "/proc/$pw_pid/limits" ]]; then
            rt_lim="$(awk '/Max realtime priority/ {print $4}' "/proc/$pw_pid/limits" 2>/dev/null || echo unknown)"
        fi
        if [[ "$rt_lim" =~ ^[0-9]+$ && "$rt_lim" -ge 80 ]]; then
            echo "[OK] User is in 'pipewire' group and live pipewire has Max realtime priority = $rt_lim"
        else
            echo "[WARN] User is in 'pipewire' group, but running pipewire has Max realtime priority = $rt_lim."
            echo "       Re-login/reboot or run: sudo systemctl restart user@$(id -u).service"
        fi
    else
        echo "[WARN] User is NOT in 'pipewire' group -> PipeWire runs at SCHED_OTHER ni=0 (below Wi-Fi dhd_dpc FF 50)."
        echo "       Run: sudo usermod -aG pipewire $target_user   (or re-run this script with --apply-system)"
    fi

    if [[ -r /proc/sys/net/ipv4/tcp_slow_start_after_idle ]]; then
        local tcp_ss
        tcp_ss="$(cat /proc/sys/net/ipv4/tcp_slow_start_after_idle)"
        if [[ "$tcp_ss" == "0" ]]; then
            echo "[OK] net.ipv4.tcp_slow_start_after_idle = 0"
        else
            echo "[WARN] net.ipv4.tcp_slow_start_after_idle = $tcp_ss (recommend 0 via --apply-system)"
        fi
    fi

    for f in "$PW_CLOCK_FILE" "$WP_HFP_FILE" "$PW_AFFINITY_FILE"; do
        if [[ -f "$f" ]]; then
            echo "[OK] Config present: $f"
        else
            echo "[MISSING] Config absent: $f"
        fi
    done

    if command -v pw-metadata >/dev/null 2>&1; then
        echo "--- PipeWire clock settings ---"
        pw-metadata -n settings 2>/dev/null | grep -E "clock\.(rate|allowed-rates|quantum|min-quantum|max-quantum)" || true
    fi

    echo "--- PipeWire / Wi-Fi thread scheduling ---"
    ps -eLo pid,cls,rtprio,ni,psr,comm | grep -E "pipewire|wireplumber|dhd_dpc" || true
}

revert_user_configs() {
    rm -f "$LEGACY_PW_RT_FILE" "$PW_CLOCK_FILE" "$WP_HFP_FILE" "$PW_AFFINITY_FILE"
    echo "[tspi-audio] Removed tspi-live user PipeWire/WirePlumber/affinity configs."
    restart_user_audio
}

MODE="${1:---apply}"
case "$MODE" in
    --apply)
        require_non_root
        write_user_configs
        restart_user_audio
        print_status
        ;;
    --apply-system)
        require_non_root
        write_user_configs
        apply_system_tuning
        restart_user_audio
        print_status
        ;;
    --status)
        require_non_root
        print_status
        ;;
    --revert)
        require_non_root
        revert_user_configs
        print_status
        ;;
    -h|--help)
        sed -n '2,10p' "$0"
        ;;
    *)
        echo "Unknown option: $MODE (use --apply, --apply-system, --status, or --revert)" >&2
        exit 2
        ;;
esac
