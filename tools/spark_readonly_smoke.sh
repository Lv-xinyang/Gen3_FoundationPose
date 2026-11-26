#!/usr/bin/env bash
# Read-only smoke test for the DGX Spark + Kinova Gen3 setup.
#
# Runs, in order: robot link, read-state (interactive credentials), depth RTSP,
# RGB-D pairing and colour RTSP. Nothing here enables motion: no mode is
# started with --execute, and read-state/depth/rgbd/camera never send commands.
#
# Usage:
#   ~/FoundationPose/tools/spark_readonly_smoke.sh
#
# Must be run in a real terminal: read-state asks for the Kinova web credentials.
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
PY_CONTROL="$ROOT/.venv-control/bin/python"
ROBOT_IP="${ROBOT_IP:-192.168.1.10}"
HOST_IP="${HOST_IP:-192.168.1.11}"
IFACE="${IFACE:-enP7s7}"
STAMP="$(date '+%Y%m%d-%H%M%S')"
LOGDIR="$ROOT/upstream/debug/smoke-$STAMP"
mkdir -p "$LOGDIR"

declare -a NAMES=() RESULTS=() LOGS=()
pass() { printf '\n[PASS] %s\n' "$1"; NAMES+=("$1"); RESULTS+=("PASS"); LOGS+=("${2:-}"); }
fail() { printf '\n[FAIL] %s\n' "$1"; NAMES+=("$1"); RESULTS+=("FAIL"); LOGS+=("${2:-}"); }
skip() { printf '\n[SKIP] %s — %s\n' "$1" "$2"; NAMES+=("$1"); RESULTS+=("SKIP"); LOGS+=(""); }

echo "=================================================================="
echo " DGX Spark + Kinova Gen3 只读冒烟测试   $STAMP"
echo " 日志目录: $LOGDIR"
echo " 本脚本不会发送任何运动指令（不使用 --execute）"
echo "=================================================================="

if [ ! -t 0 ]; then
  echo "ERROR: 必须在真正的终端里运行（read-state 需要交互输入密码）。" >&2
  exit 2
fi

echo
echo "########## 1/5 机器人链路 ##########"
{
  echo "--- route ---"
  ip route get "$ROBOT_IP" 2>&1 | head -2
  echo "--- carrier ---"
  echo "carrier=$(cat "/sys/class/net/$IFACE/carrier" 2>/dev/null || echo '?')"
  echo "--- ping -I $HOST_IP ---"
  ping -c 4 -W 1 -I "$HOST_IP" "$ROBOT_IP" 2>&1 | tail -3
  echo "--- arp ---"
  ip neigh show "$ROBOT_IP" dev "$IFACE" 2>&1
  echo "--- ports ---"
  for port in 80 10000 554; do
    printf 'port %-6s ' "$port"
    if timeout 4 bash -c "exec 3<>/dev/tcp/$ROBOT_IP/$port" 2>/dev/null; then echo OPEN; else echo closed; fi
  done
} 2>&1 | tee "$LOGDIR/1-link.log"

route_line="$(ip route get "$ROBOT_IP" 2>/dev/null | head -1)"
if [[ "$route_line" == *"dev $IFACE"* && "$route_line" == *"src $HOST_IP"* ]]; then
  if ping -c 2 -W 1 -I "$HOST_IP" "$ROBOT_IP" >/dev/null 2>&1; then
    pass "机器人链路（路由 + ping）" "$LOGDIR/1-link.log"
  else
    fail "机器人链路：路由正确但 ping 不通（检查机械臂电源/Status 灯/网线）" "$LOGDIR/1-link.log"
  fi
else
  fail "机器人链路：路由不是 dev $IFACE src $HOST_IP，先运行 ~/kinova-network/kinova_network.sh" "$LOGDIR/1-link.log"
fi

if [ "${RESULTS[-1]}" = "FAIL" ]; then
  echo
  echo "链路不通，后续步骤跳过。先修网络再重跑本脚本。"
  exit 1
fi

echo
echo "########## 2/5 read-state（会要求输入 Kinova 用户名/密码）##########"
echo "提示：密码不回显、不保存。"
timeout 180 python3 run_linux.py read-state 2>&1 | tee "$LOGDIR/2-read-state.log"
code=${PIPESTATUS[0]}
state_report="$(ls -dt "$ROOT"/upstream/debug/gen3-state-* 2>/dev/null | head -1)"
if [ "$code" -eq 0 ] && [ -n "$state_report" ]; then
  pass "read-state（报告: ${state_report#$ROOT/}）" "$LOGDIR/2-read-state.log"
  echo "--- 报告关键字段 ---"
  python3 - "$state_report" <<'PY' 2>&1 | tee -a "$LOGDIR/2-read-state.log"
import json, sys
from pathlib import Path
report = Path(sys.argv[1]) / 'report.json'
try:
    data = json.loads(report.read_text())
except Exception as exc:  # report shape is not assumed
    print(f"  报告读取失败: {type(exc).__name__}: {exc}")
    raise SystemExit(0)
print("  top-level keys:", sorted(data.keys()))
for key in ('sdk_version', 'robot_ip', 'outcome'):
    if key in data:
        print(f"  {key:12}: {data[key]}")
for key in ('metadata', 'camera', 'calibration', 'depth'):
    value = data.get(key)
    if isinstance(value, dict):
        interesting = {k: value[k] for k in
                       ('serial_number', 'firmware_version', 'sensor', 'depth_unit',
                        'read_errors', 'width', 'height')
                       if k in value}
        print(f"  {key:12}: keys={sorted(value.keys())[:8]}" +
              (f" -> {interesting}" if interesting else ""))
PY
else
  fail "read-state（退出码 $code）" "$LOGDIR/2-read-state.log"
  echo
  echo "read-state 失败：深度流、预览和跟随都依赖它的报告，后续步骤跳过。"
  exit 1
fi

echo
echo "########## 3/5 深度 RTSP（10 秒，无窗口）##########"
timeout 120 python3 run_linux.py depth --seconds 10 --no-preview 2>&1 | tee "$LOGDIR/3-depth.log"
code=${PIPESTATUS[0]}
fps="$(grep -oE 'Depth receive FPS: [0-9.]+' "$LOGDIR/3-depth.log" | tail -1)"
if [ "$code" -eq 0 ] && [ -n "$fps" ]; then pass "深度 RTSP（$fps）" "$LOGDIR/3-depth.log"; else fail "深度 RTSP（退出码 $code）" "$LOGDIR/3-depth.log"; fi

echo
echo "########## 4/5 RGB-D 配对（15 秒，无窗口）##########"
timeout 120 python3 run_linux.py rgbd --seconds 15 --no-preview 2>&1 | tee "$LOGDIR/4-rgbd.log"
code=${PIPESTATUS[0]}
if [ "$code" -eq 0 ]; then pass "RGB-D 配对" "$LOGDIR/4-rgbd.log"; else fail "RGB-D 配对（退出码 $code）" "$LOGDIR/4-rgbd.log"; fi

echo
echo "########## 5/5 彩色 RTSP（10 秒，无窗口）##########"
timeout 120 python3 run_linux.py camera --seconds 10 --no-preview 2>&1 | tee "$LOGDIR/5-color.log"
code=${PIPESTATUS[0]}
fps="$(grep -oE 'Measured receive FPS: [0-9.]+' "$LOGDIR/5-color.log" | tail -1)"
if [ "$code" -eq 0 ]; then pass "彩色 RTSP（${fps:-无帧率行}）" "$LOGDIR/5-color.log"; else fail "彩色 RTSP（退出码 $code）" "$LOGDIR/5-color.log"; fi

echo
echo "=================================================================="
echo " 汇总"
echo "=================================================================="
for i in "${!NAMES[@]}"; do
  printf '  %-6s %-46s %s\n' "${RESULTS[$i]}" "${NAMES[$i]}" "${LOGS[$i]#$ROOT/}"
done
echo
fails=0
for r in "${RESULTS[@]}"; do [ "$r" = "FAIL" ] && fails=$((fails+1)); done
if [ "$fails" -eq 0 ]; then
  echo "只读链路全部通过。下一步是交互测试（两个终端 + 圈选），需人工操作。"
else
  echo "有 $fails 项失败，日志见 $LOGDIR"
fi
exit "$fails"
