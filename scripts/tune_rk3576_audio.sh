#!/usr/bin/env bash
# Tier 0 audio & network latency tuning for LCSC TaishanPi 3M (RK3576, Debian 12 arm64)
# PipeWire 0.3.65 + WirePlumber 0.4.13 + BlueZ 5.66 (non-root user `lckfb`).
#
# Usage:
#   ./scripts/tune_rk3576_audio.sh --apply [--no-aec]         # User-level PipeWire/WirePlumber/A72 + WebRTC AEC (no sudo)
#   ./scripts/tune_rk3576_audio.sh --apply-system [--no-aec]  # User-level + system RT group & TCP sysctl (uses sudo)
#   ./scripts/tune_rk3576_audio.sh --status                   # Read-only status check
#   ./scripts/tune_rk3576_audio.sh --revert                   # Remove user-level tspi-live audio configs

set -euo pipefail

PW_CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/pipewire/pipewire.conf.d"
WP_BT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/wireplumber/bluetooth.lua.d"
PW_UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/pipewire.service.d"

LEGACY_PW_RT_FILE="$PW_CONF_DIR/10-tspi-rt.conf"
PW_CLOCK_FILE="$PW_CONF_DIR/20-tspi-voice-clock.conf"
PW_AEC_FILE="$PW_CONF_DIR/30-tspi-aec.conf"
WP_HFP_FILE="$WP_BT_DIR/51-tspi-hfp.lua"
PW_AFFINITY_FILE="$PW_UNIT_DIR/10-tspi-audio.conf"
SYSCTL_FILE="/etc/sysctl.d/99-tspi-live-audio.conf"
ENABLE_AEC=1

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

collect_connected_bt_audio_macs() {
    # Prefer PipeWire's active bluez_card.* list so ONLY Bluetooth audio devices are bounced
    # (never disconnecting Bluetooth keyboards, mice, or HID controllers!).
    local macs=""
    if command -v pw-dump >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
        macs="$(python3 - <<'PY' 2>/dev/null || true
import json, re, subprocess
mac_re = re.compile(r"^[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5}$")
card_mac_re = re.compile(r"bluez_card\.([0-9A-Fa-f]{2}(?:_[0-9A-Fa-f]{2}){5})")
try:
    objs = json.loads(subprocess.check_output(["pw-dump"], text=True, timeout=4))
except Exception:
    objs = []
seen = set()
for o in objs if isinstance(objs, list) else []:
    if o.get("type") != "PipeWire:Interface:Device":
        continue
    props = (o.get("info") or {}).get("props") or {}
    dname = str(props.get("device.name") or "")
    if not dname.startswith("bluez_card."):
        continue
    mac = str(props.get("api.bluez5.address") or "").strip().upper()
    if not mac_re.match(mac):
        m = card_mac_re.search(dname)
        if m:
            mac = m.group(1).replace("_", ":").upper()
    if mac_re.match(mac) and mac not in seen:
        seen.add(mac)
        print(mac)
PY
)"
    fi
    if [[ -z "$macs" ]] && command -v bluetoothctl >/dev/null 2>&1; then
        local line mac info
        while IFS= read -r line; do
            mac="$(awk '/^Device / {print $2}' <<<"$line" | tr '[:lower:]' '[:upper:]')"
            if [[ "$mac" =~ ^([0-9A-F]{2}:){5}[0-9A-F]{2}$ ]]; then
                info="$(timeout 4 bluetoothctl info "$mac" 2>/dev/null || true)"
                # Match HFP (111e), A2DP Sink (110b), HSP (1108), or A2DP Source (110a) UUID lines only
                # (never match Name:/Alias: lines so e.g. "Headset Mouse Combo" HID devices are ignored).
                if grep -Eqi '^[[:space:]]*UUID:[[:space:]].*(000011(1e|0b|08|0a)-|Handsfree|Audio Sink|Headset)' <<<"$info"; then
                    macs="${macs:+$macs$'\n'}$mac"
                fi
            fi
        done < <(timeout 4 bluetoothctl devices Connected 2>/dev/null || true)
    fi
    printf '%s\n' "$macs" | awk 'NF && !seen[$0]++'
}

restart_user_audio() {
    local bt_macs=""
    bt_macs="$(collect_connected_bt_audio_macs || true)"
    if command -v systemctl >/dev/null 2>&1; then
        echo "[tspi-audio] Reloading user systemd & restarting pipewire + wireplumber..."
        systemctl --user daemon-reload || true
        systemctl --user restart pipewire wireplumber || true
        sleep 1.2
    fi
    # BlueZ 5.66 + PipeWire 0.3.65 leaves an already-connected HFP headset's eSCO uplink in a
    # half-dead all-zero state (degraded profile list, 0/9600 samples) across a PipeWire restart.
    # Cleanly bounce ONLY previously active Bluetooth audio devices to restore a live HFP channel.
    if [[ -n "$bt_macs" ]] && command -v bluetoothctl >/dev/null 2>&1; then
        local mac
        while IFS= read -r mac; do
            [[ -z "$mac" ]] && continue
            echo "[tspi-audio] Reconnecting Bluetooth audio device $mac to refresh HFP eSCO uplink..."
            timeout 6 bluetoothctl disconnect "$mac" >/dev/null 2>&1 || true
            sleep 1.2
            if ! timeout 10 bluetoothctl connect "$mac" >/dev/null 2>&1; then
                echo "[tspi-audio] WARN: Failed to reconnect Bluetooth audio device $mac (may be powered off or out of range)." >&2
            fi
        done <<<"$bt_macs"
        sleep 1.5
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
# rounding so 16 kHz HFP mSBC (7.5 ms = 120 samples) and PipeWire WebRTC AEC
# (libspa-aec-webrtc.so hard 10.0 ms = 160 samples multiple constraint) align on their
# exact least common multiple: LCM(7.5 ms, 10.0 ms) = 30.0 ms = 480 @ 16 kHz = 1440 @ 48 kHz.
# Locking min-quantum = 1440 also prevents arbitrary clients (e.g. 1024/48000 = 21.33 ms)
# from dropping below 30 ms and triggering WebRTC AEC clipping or ES8388 impossible timeouts.
# NOTE: Do NOT include 24000 here — RK3576 onboard ES8388 hardware PLL does not support
# 24 kHz (ALSA rounds 24000 -> 22050 and faults the sink); keeping [16000 48000] gives
# zero-resampling 16 kHz BT HFP / ES8388 and clean 2x integer 24k->48k ES8388 playback.
context.properties = {
    default.clock.rate          = 48000
    default.clock.allowed-rates = [ 16000 48000 ]
    clock.power-of-two-quantum  = false
    default.clock.quantum       = 1440
    default.clock.min-quantum   = 1440
    default.clock.max-quantum   = 2880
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

    # Optional PipeWire WebRTC acoustic echo cancellation (AEC) virtual nodes.
    # Bluetooth headsets sending AT+NREC=0 disable headset-side NREC and delegate echo cancellation
    # to the host; without host AEC, assistant TTS leaks into the HFP mic and self-triggers actions.
    if [[ "$ENABLE_AEC" -eq 1 ]]; then
        local has_ec_mod=0 has_webrtc_spa=0
        if compgen -G "/usr/lib*/pipewire-0.3/libpipewire-module-echo-cancel.so" >/dev/null 2>&1 \
            || compgen -G "/usr/lib/*-linux-gnu/pipewire-0.3/libpipewire-module-echo-cancel.so" >/dev/null 2>&1; then
            has_ec_mod=1
        fi
        if compgen -G "/usr/lib*/spa-0.2/aec/libspa-aec-webrtc.so" >/dev/null 2>&1 \
            || compgen -G "/usr/lib/*-linux-gnu/spa-0.2/aec/libspa-aec-webrtc.so" >/dev/null 2>&1; then
            has_webrtc_spa=1
        fi
        if [[ "$has_ec_mod" -eq 1 && "$has_webrtc_spa" -eq 1 ]]; then
            cat > "$PW_AEC_FILE" <<'EOF'
# Managed by tspi-live (scripts/tune_rk3576_audio.sh)
# PipeWire 0.3.65+ WebRTC AEC virtual nodes for full-duplex HFP mSBC (AT+NREC=0) & ES8388 voice.
# IMPORTANT: priority.session/driver = 0 keeps tspi_aec_sink / tspi_aec_source from hijacking
# PipeWire's default sink/source so tspi_aec_playback / tspi_aec_capture always follow the active
# physical default (Bluetooth HFP headset when connected, else onboard ES8388).
context.modules = [
    { name = libpipewire-module-echo-cancel
      args = {
          library.name   = aec/libspa-aec-webrtc
          # Exact LCM(7.5 ms mSBC, 10.0 ms WebRTC AEC) = 30.0 ms = 480 samples @ 16 kHz
          node.latency   = 480/16000
          audio.rate     = 16000
          audio.channels = 1
          audio.position = [ MONO ]
          aec.args = {
              webrtc.gain_control       = false
              webrtc.extended_filter    = true
              webrtc.delay_agnostic     = true
              webrtc.noise_suppression  = true
              webrtc.high_pass_filter   = true
              webrtc.voice_detection    = false
          }
          capture.props = {
              node.name        = "tspi_aec_capture"
              node.description = "TSPI AEC Capture"
              node.passive     = true
              audio.rate       = 16000
              audio.channels   = 1
              audio.position   = [ MONO ]
          }
          source.props = {
              node.name        = "tspi_aec_source"
              node.description = "TSPI Echo-Cancelled Mic"
              media.class      = "Audio/Source"
              priority.session = 0
              priority.driver  = 0
              audio.rate       = 16000
              audio.channels   = 1
              audio.position   = [ MONO ]
          }
          sink.props = {
              node.name        = "tspi_aec_sink"
              node.description = "TSPI Echo-Cancelled Speaker"
              media.class      = "Audio/Sink"
              priority.session = 0
              priority.driver  = 0
              audio.rate       = 16000
              audio.channels   = 1
              audio.position   = [ MONO ]
          }
          playback.props = {
              node.name        = "tspi_aec_playback"
              node.description = "TSPI AEC Playback"
              node.passive     = true
              audio.rate       = 16000
              audio.channels   = 1
              audio.position   = [ MONO ]
          }
      }
    }
]
EOF
        else
            rm -f "$PW_AEC_FILE"
            echo "[tspi-audio] WARN: PipeWire WebRTC AEC plugin not found; skipping $PW_AEC_FILE."
        fi
    else
        rm -f "$PW_AEC_FILE"
    fi

    echo "[tspi-audio] Wrote:"
    echo "  - $PW_CLOCK_FILE"
    echo "  - $WP_HFP_FILE"
    if [[ -f "$PW_AEC_FILE" ]]; then
        echo "  - $PW_AEC_FILE (WebRTC AEC: tspi_aec_source / tspi_aec_sink @ 16kHz MONO, 480/16000 = 30ms)"
    fi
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

    for f in "$PW_CLOCK_FILE" "$PW_AEC_FILE" "$WP_HFP_FILE" "$PW_AFFINITY_FILE"; do
        if [[ -f "$f" ]]; then
            echo "[OK] Config present: $f"
        else
            echo "[MISSING] Config absent: $f"
        fi
    done

    if command -v pw-dump >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
        python3 - <<'PY' 2>/dev/null || true
import json, subprocess
objs = json.loads(subprocess.check_output(["pw-dump"], text=True, timeout=4))
found = {}
latencies = {}
defaults = {}
for o in objs:
    otype = o.get("type")
    if otype == "PipeWire:Interface:Node":
        info = o.get("info") or {}
        props = info.get("props") or {}
        name = str(props.get("node.name") or "")
        if name in ("tspi_aec_source", "tspi_aec_sink"):
            found[name] = str(info.get("state") or "unknown")
            latencies[name] = str(props.get("node.latency") or "")
    elif otype == "PipeWire:Interface:Metadata":
        mname = str((o.get("props") or {}).get("metadata.name") or "")
        if mname and mname != "default":
            continue
        for item in (o.get("metadata") or []):
            if not isinstance(item, dict):
                continue
            k = str(item.get("key") or "")
            if k in ("default.audio.sink", "default.audio.source", "default.configured.audio.sink", "default.configured.audio.source"):
                v = item.get("value")
                if isinstance(v, dict):
                    defaults[k] = str(v.get("name") or "")
                elif isinstance(v, str):
                    try:
                        parsed = json.loads(v)
                        if isinstance(parsed, dict):
                            defaults[k] = str(parsed.get("name") or "")
                        elif isinstance(parsed, str):
                            defaults[k] = parsed.strip()
                        else:
                            defaults[k] = v.strip()
                    except Exception:
                        defaults[k] = v.strip()
if len(found) == 2:
    src_st, sink_st = found["tspi_aec_source"], found["tspi_aec_sink"]
    src_lat = latencies.get("tspi_aec_source", "")
    sink_lat = latencies.get("tspi_aec_sink", "")
    bad_lats = []
    for nname, lat in (("tspi_aec_source", src_lat), ("tspi_aec_sink", sink_lat)):
        if not lat:
            continue
        try:
            num_s, den_s = lat.split("/", 1)
            num, den = int(num_s), int(den_s)
            # WebRTC AEC requires exact integer multiples of 10 ms (num * 100 % den == 0)
            if den <= 0 or num <= 0 or (num * 100) % den != 0:
                bad_lats.append(f"{nname}={lat}")
        except Exception:
            bad_lats.append(f"{nname}={lat}")
    loop = any(defaults.get(k) == "tspi_aec_sink" for k in ("default.audio.sink", "default.configured.audio.sink")) or any(
        defaults.get(k) == "tspi_aec_source" for k in ("default.audio.source", "default.configured.audio.source")
    )
    if src_st.lower() == "error" or sink_st.lower() == "error":
        print(f"[WARN] WebRTC AEC node in error state: tspi_aec_source={src_st}, tspi_aec_sink={sink_st}")
    elif loop:
        print(f"[WARN] WebRTC AEC loop risk: tspi_aec_* is configured as PipeWire default ({defaults})")
    elif bad_lats:
        print(f"[WARN] WebRTC AEC latency not a valid 10ms multiple ({', '.join(bad_lats)}; recommend 480/16000; re-run --apply)")
    else:
        lat_desc = src_lat if src_lat == sink_lat else f"{src_lat or 'default'}/{sink_lat or 'default'}"
        print(f"[OK] WebRTC AEC nodes active: tspi_aec_source={src_st}, tspi_aec_sink={sink_st} (latency={lat_desc or 'default'})")
else:
    print("[INFO] WebRTC AEC nodes not loaded (run --apply to enable)")
PY
    fi

    if command -v pw-metadata >/dev/null 2>&1; then
        echo "--- PipeWire clock settings ---"
        pw-metadata -n settings 2>/dev/null | grep -E "clock\.(rate|allowed-rates|quantum|min-quantum|max-quantum)" || true
    fi

    echo "--- PipeWire / Wi-Fi thread scheduling ---"
    ps -eLo pid,cls,rtprio,ni,psr,comm | grep -E "pipewire|wireplumber|dhd_dpc" || true
}

revert_user_configs() {
    rm -f "$LEGACY_PW_RT_FILE" "$PW_CLOCK_FILE" "$PW_AEC_FILE" "$WP_HFP_FILE" "$PW_AFFINITY_FILE"
    echo "[tspi-audio] Removed tspi-live user PipeWire/AEC/WirePlumber/affinity configs."
    restart_user_audio
}

MODE="--apply"
for arg in "$@"; do
    case "$arg" in
        --apply|--apply-system|--status|--revert|-h|--help)
            MODE="$arg"
            ;;
        --no-aec)
            ENABLE_AEC=0
            ;;
        *)
            echo "Unknown option: $arg (use --apply, --apply-system, --status, --revert, or --no-aec)" >&2
            exit 2
            ;;
    esac
done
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
