#!/usr/bin/env bash
# Continue locally during the Wi-Fi outage and restore the exact prior profile.
set -euo pipefail
trap '' HUP

work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
interface=${1:?Usage: run_tello_hover.sh WIFI_INTERFACE TELLO_SSID}
ssid=${2:?Usage: run_tello_hover.sh WIFI_INTERFACE TELLO_SSID}
python=${TELLO_PYTHON:-"$work/../.venv/bin/python"}
if [[ ! -x "$python" ]]; then
    echo "Set TELLO_PYTHON to a Python interpreter with the Tello dependencies installed" >&2
    exit 1
fi
previous_uuid=$(nmcli -t -f UUID,DEVICE connection show --active |
    awk -F: -v device="$interface" '$2 == device { print $1; exit }')
if [[ -z "$previous_uuid" ]]; then
    echo "No active Wi-Fi profile to restore on $interface" >&2
    exit 1
fi

restore_connection() {
    local result=$?
    trap - EXIT
    if ! nmcli --wait 20 connection up uuid "$previous_uuid" ifname "$interface"; then
        sleep 2
        if ! nmcli --wait 20 connection up uuid "$previous_uuid" ifname "$interface"; then
            echo "Could not restore Wi-Fi profile $previous_uuid" >&2
            exit 2
        fi
    fi
    exit "$result"
}

mkdir -p "$work/runs"
run_root=$(mktemp -d "$work/runs/supervised-XXXXXX")
echo "Offline plan and journal: $run_root/mission.log"
exec >>"$run_root/mission.log" 2>&1
trap restore_connection EXIT
echo "Previous profile UUID: $previous_uuid"
nmcli --wait 15 device wifi connect "$ssid" ifname "$interface"
route=$(ip -o route get 192.168.10.1)
echo "$route"
if [[ "$route" != *" dev $interface "* || "$route" == *" via "* ]]; then
    echo "Tello has no direct route through $interface" >&2
    exit 1
fi
timeout --signal=TERM --kill-after=30s 65s \
    "$python" "$work/hover_test.py" --output "$run_root"
