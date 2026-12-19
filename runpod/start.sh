#!/usr/bin/env bash
# Entry point for the all-in-one image: prepares settings, then starts the
# transcriber, Prometheus and Grafana under supervisord.
set -euo pipefail

say() { echo "[start] $*"; }

# ---- Ports (each one must also be listed under "Expose HTTP Ports" on RunPod)
export APP_PORT="${APP_PORT:-5000}"
export GRAFANA_PORT="${GRAFANA_PORT:-3000}"
export PROMETHEUS_PORT="${PROMETHEUS_PORT:-9090}"
for p in "$APP_PORT" "$GRAFANA_PORT" "$PROMETHEUS_PORT"; do
    [[ "$p" =~ ^[0-9]+$ ]] && (( p > 0 && p < 65536 )) || { say "Invalid port: $p"; exit 1; }
done
if [[ "$APP_PORT" == "$GRAFANA_PORT" || "$APP_PORT" == "$PROMETHEUS_PORT" || "$GRAFANA_PORT" == "$PROMETHEUS_PORT" ]]; then
    say "APP_PORT, GRAFANA_PORT and PROMETHEUS_PORT must all be different"; exit 1
fi

# ---- Storage: everything that should survive a restart goes on the volume
PERSIST_DIR="${PERSIST_DIR:-/workspace}"
export DATA_DIR="${DATA_DIR:-$PERSIST_DIR/transcriber-data}"
export HF_HOME="${HF_HOME:-$PERSIST_DIR/huggingface}"
export PROMETHEUS_DATA_DIR="${PROMETHEUS_DATA_DIR:-$PERSIST_DIR/prometheus}"
export GF_PATHS_DATA="${GF_PATHS_DATA:-$PERSIST_DIR/grafana}"
export PROMETHEUS_RETENTION="${PROMETHEUS_RETENTION:-15d}"
mkdir -p "$DATA_DIR" "$HF_HOME" "$PROMETHEUS_DATA_DIR" "$GF_PATHS_DATA"

random() { python3 -c 'import secrets; print(secrets.token_urlsafe(18))'; }

# ---- Transcriber
if [[ -z "${SECRET_KEY:-}" ]]; then
    # keep people signed in across restarts without asking for one
    key_file="$PERSIST_DIR/.secret_key"
    [[ -s "$key_file" ]] || (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > "$key_file")
    SECRET_KEY="$(cat "$key_file")"
    export SECRET_KEY
fi
[[ -n "${APP_PASSWORD:-}" ]] || say "APP_PASSWORD is not set: a one-time admin password is printed below by the app."

# ---- Prometheus: scrape the app on localhost, optional password on the web UI
export PROMETHEUS_USER="${PROMETHEUS_USER:-admin}"
mkdir -p /etc/prometheus
cat > /etc/prometheus/prometheus.yml <<EOF
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: whisper-app
    static_configs:
      - targets: ['127.0.0.1:${APP_PORT}']
EOF
if [[ -n "${PROMETHEUS_PASSWORD:-}" ]]; then
    hash="$(PW="$PROMETHEUS_PASSWORD" python3 -c 'import bcrypt, os; print(bcrypt.hashpw(os.environ["PW"].encode(), bcrypt.gensalt()).decode())')"
    printf 'basic_auth_users:\n  %s: %s\n' "$PROMETHEUS_USER" "$hash" > /etc/prometheus/web.yml
    export PROMETHEUS_BASIC_AUTH=true
else
    : > /etc/prometheus/web.yml
    export PROMETHEUS_BASIC_AUTH=false PROMETHEUS_PASSWORD=""
    say "PROMETHEUS_PASSWORD is not set: the Prometheus page on port $PROMETHEUS_PORT has no login."
fi
export PROMETHEUS_URL="http://127.0.0.1:${PROMETHEUS_PORT}"

# ---- Grafana
export GF_SERVER_HTTP_PORT="$GRAFANA_PORT"
export GF_PATHS_PROVISIONING=/etc/grafana/provisioning
export GRAFANA_DASHBOARDS_DIR=/etc/grafana/dashboards
export GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH="$GRAFANA_DASHBOARDS_DIR/transcriber.json"
export GF_USERS_ALLOW_SIGN_UP=false
export GF_ANALYTICS_REPORTING_ENABLED=false
export GF_ANALYTICS_CHECK_FOR_UPDATES=false
export GF_PLUGINS_PREINSTALL_DISABLED=true  # no internet calls for extra plugins
export GF_LOG_LEVEL="${GF_LOG_LEVEL:-warn}"
export GF_SECURITY_ADMIN_USER="${GRAFANA_ADMIN_USER:-admin}"
if [[ -z "${GRAFANA_ADMIN_PASSWORD:-}" ]]; then
    GRAFANA_ADMIN_PASSWORD="$(random)"
    say "GRAFANA_ADMIN_PASSWORD is not set. One-time Grafana password for '$GF_SECURITY_ADMIN_USER': $GRAFANA_ADMIN_PASSWORD"
fi
export GF_SECURITY_ADMIN_PASSWORD="$GRAFANA_ADMIN_PASSWORD"
if [[ -f "$GF_PATHS_DATA/grafana.db" ]]; then
    # Grafana only reads the admin password on first start; keep it in step with the setting
    /usr/share/grafana/bin/grafana cli --homepath /usr/share/grafana \
        admin reset-admin-password "$GRAFANA_ADMIN_PASSWORD" >/dev/null 2>&1 \
        || say "Could not update the Grafana admin password (it keeps its old value)"
fi

# ---- Public addresses on RunPod (https://<pod id>-<port>.proxy.runpod.net)
if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    base="https://${RUNPOD_POD_ID}"
    export GF_SERVER_ROOT_URL="${GF_SERVER_ROOT_URL:-$base-$GRAFANA_PORT.proxy.runpod.net/}"
    export PROMETHEUS_EXTERNAL_URL="${PROMETHEUS_EXTERNAL_URL:-$base-$PROMETHEUS_PORT.proxy.runpod.net/}"
    say "Transcriber: $base-$APP_PORT.proxy.runpod.net"
    say "Grafana:     $GF_SERVER_ROOT_URL"
    say "Prometheus:  $PROMETHEUS_EXTERNAL_URL"
else
    export PROMETHEUS_EXTERNAL_URL="${PROMETHEUS_EXTERNAL_URL:-http://localhost:$PROMETHEUS_PORT/}"
    say "Transcriber on port $APP_PORT, Grafana on $GRAFANA_PORT, Prometheus on $PROMETHEUS_PORT"
fi

exec supervisord -c /etc/supervisord.conf
