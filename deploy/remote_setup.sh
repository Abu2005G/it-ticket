#!/usr/bin/env bash
# Runs ON the VM as root (gcp_vm.sh calls it). Installs the app from ~/it-ticket.tgz into /opt/it-ticket and
# runs the API (localhost:8000) and the console (0.0.0.0:8501) as systemd services. Safe to re-run for updates.
set -euo pipefail

APP=/opt/it-ticket
SVC_USER=itticket
SVC_HOME=/var/lib/itticket
BUNDLE="/home/${SUDO_USER:?run with sudo}/it-ticket.tgz"
TORCH="torch==2.15.0+cpu"
export UV_PYTHON_INSTALL_DIR=/opt/uv-python   # shared, readable by the service user

echo "==> packages"
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates >/dev/null
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
fi

echo "==> app files"
id "$SVC_USER" >/dev/null 2>&1 || useradd --system --create-home --home-dir "$SVC_HOME" --shell /usr/sbin/nologin "$SVC_USER"
systemctl stop it-ticket-console it-ticket-api 2>/dev/null || true
mkdir -p "$APP"
# keep the VM's own data/ on updates (tickets, feedback and audit runs created in the demo live there)
if [ -d "$APP/data" ] && [ "${RESET_DATA:-0}" != 1 ]; then
  tar -xzf "$BUNDLE" -C "$APP" --exclude=./data
else
  tar -xzf "$BUNDLE" -C "$APP"
fi
chown -R "$SVC_USER": "$APP"
[ -f "$APP/.env" ] && chmod 600 "$APP/.env"

echo "==> python 3.14 venv + pinned dependencies (CPU torch)"
uv python install 3.14
[ -x "$APP/.venv/bin/python" ] || uv venv --python 3.14 "$APP/.venv"
uv pip install -q -p "$APP/.venv/bin/python" "$TORCH" --index-url https://download.pytorch.org/whl/cpu
uv pip install -q -p "$APP/.venv/bin/python" -r "$APP/deploy/requirements.lock"
chown -R "$SVC_USER": "$APP"

echo "==> download models once (bge-small embeddings + MiniLM reranker)"
sudo -u "$SVC_USER" HOME="$SVC_HOME" bash -c "cd $APP && .venv/bin/python - <<'EOF'
from app.models import Embedder, Reranker
e = Embedder(); r = Reranker(e)
assert e.name != 'hashing', 'embedding model failed to load'
assert r.ce is not None, 'reranker failed to load'
print('models ok:', e.name)
EOF"

echo "==> systemd services"
cat > /etc/systemd/system/it-ticket-api.service <<EOF
[Unit]
Description=IT ticket assistant API
After=network-online.target
[Service]
User=$SVC_USER
Environment=HOME=$SVC_HOME HF_HUB_OFFLINE=1 ANONYMIZED_TELEMETRY=False
WorkingDirectory=$APP
ExecStart=$APP/.venv/bin/uvicorn app.api:app --host 127.0.0.1 --port 8000
Restart=on-failure
[Install]
WantedBy=multi-user.target
EOF
cat > /etc/systemd/system/it-ticket-console.service <<EOF
[Unit]
Description=IT ticket assistant console (Streamlit)
After=it-ticket-api.service
Wants=it-ticket-api.service
[Service]
User=$SVC_USER
Environment=HOME=$SVC_HOME TICKET_API=http://127.0.0.1:8000
WorkingDirectory=$APP
ExecStart=$APP/.venv/bin/streamlit run console.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --browser.gatherUsageStats false
Restart=on-failure
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now it-ticket-api it-ticket-console

echo "==> waiting for the API"
for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/health; then echo; echo "API ok"; exit 0; fi
  sleep 2
done
echo "API did not come up; logs:"; journalctl -u it-ticket-api -n 50 --no-pager; exit 1
