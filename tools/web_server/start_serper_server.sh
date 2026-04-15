#!/bin/bash

: "${SERVER_HOST:?Please set SERVER_HOST in environment.sh}"
: "${WEBSEARCH_PORT:?Please set WEBSEARCH_PORT in environment.sh}"

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$DIR/logs/$SERVER_HOST";   mkdir -p "$LOG_DIR"

cmd=$1
if [[ ! "$cmd" =~ ^(start|stop|status|test)$ ]]; then
  echo "Usage: $0 [start|stop|status|test]"
  echo "  start  : Start training mode servers (Serper)"
  echo "  stop   : Stop all servers"
  echo "  status : Check server status"
  echo "  test   : Test server functionality"
  exit 1
fi

# =====================================================================================================================
#                                      start
# =====================================================================================================================

if [[ "$cmd" == "start" ]]; then
  echo "Starting training mode servers..."

  # SerperCache
  logf="$LOG_DIR/SerperCache_$WEBSEARCH_PORT_$(date +%Y%m%d_%H%M%S).log"
  if sudo netstat -tulnp | grep -q ":$WEBSEARCH_PORT "; then
    echo "SerperCache is already running on port $WEBSEARCH_PORT"
  else
    echo "Starting SerperCache on port $WEBSEARCH_PORT..."
    nohup python -u "$DIR/server/cache_serper_server_v2.py" > "$logf" 2>&1 &
  fi

# =====================================================================================================================
#                                      test
# =====================================================================================================================

elif [[ "$cmd" == "test" ]]; then
  echo "--------------------Starting test for serper cache ------------------"
  python -u "$DIR/server_tests/test_cache_serper_server_v2.py"           "http://$SERVER_HOST:$WEBSEARCH_PORT/search"
  echo "-------------------------Test completed--------------------------"

# =====================================================================================================================
#                                      stop
# =====================================================================================================================

elif [[ "$cmd" == "stop" ]]; then
  echo "Stopping all servers..."

  # SerperCache - stop by port  
  port_info=$(sudo netstat -tulnp | grep ":$WEBSEARCH_PORT ")
  if [[ -n "$port_info" ]]; then
    # Extract PID from netstat output (format: protocol recv-q send-q local-address foreign-address state pid/program)
    pids=($(echo "$port_info" | awk '{print $7}' | grep -o '^[0-9]*' | sort -u))
    echo "Found ${#pids[@]} process(es) on port $WEBSEARCH_PORT"
    for pid in "${pids[@]}"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        echo "Stopping SerperCache process (PID $pid)"
        if kill "$pid" 2>/dev/null; then
          # Wait up to 5 seconds for graceful shutdown
          for i in {1..10}; do
            if ! kill -0 "$pid" 2>/dev/null; then
              echo "Stopped SerperCache (PID $pid)"
              break
            fi
            sleep 0.5
          done
          # Force kill if still running
          if kill -0 "$pid" 2>/dev/null; then
            if kill -9 "$pid" 2>/dev/null; then
              echo "Force stopped SerperCache (PID $pid)"
            else
              echo "Warning: Unable to force stop SerperCache (PID $pid)"
            fi
          fi
        else
          echo "Warning: Unable to stop SerperCache (PID $pid)"
        fi
      fi
    done
  else
    echo "No processes found on port $WEBSEARCH_PORT"
  fi

# =====================================================================================================================
#                                      status
# =====================================================================================================================

else

  # SerperCache
  if sudo netstat -tulnp | grep -q ":$WEBSEARCH_PORT "; then
    echo "SerperCache is running on port $WEBSEARCH_PORT"
  else
    echo "SerperCache is not running"
  fi
fi