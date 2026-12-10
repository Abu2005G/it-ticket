#!/usr/bin/env bash
# Deploy the IT ticket assistant to one Compute Engine VM. Run from your laptop after `gcloud auth login`.
#   PROJECT=my-project ./deploy/gcp_vm.sh          # first deploy, or update the code (VM data is kept)
#   RESET_DATA=1 PROJECT=my-project ./deploy/gcp_vm.sh   # also replace the VM's data/ with your local one
# Optional: ZONE (default asia-south1-a), VM (it-ticket), MACHINE (e2-standard-4),
#           SOURCE_RANGES (who may open the console; default 0.0.0.0/0 = anyone with the URL).
set -euo pipefail

: "${PROJECT:?set PROJECT=<your GCP project id>}"
ZONE="${ZONE:-asia-south1-a}"
VM="${VM:-it-ticket}"
MACHINE="${MACHINE:-e2-standard-4}"
SOURCE_RANGES="${SOURCE_RANGES:-0.0.0.0/0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
G=(gcloud --project "$PROJECT" --quiet)

echo "==> enabling Compute Engine API"
"${G[@]}" services enable compute.googleapis.com

if ! "${G[@]}" compute instances describe "$VM" --zone "$ZONE" >/dev/null 2>&1; then
  echo "==> creating VM $VM ($MACHINE, $ZONE)"
  "${G[@]}" compute instances create "$VM" --zone "$ZONE" --machine-type "$MACHINE" \
    --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
    --boot-disk-size 30GB --tags it-ticket-console
fi

if ! "${G[@]}" compute firewall-rules describe allow-it-ticket-console >/dev/null 2>&1; then
  echo "==> opening port 8501 to $SOURCE_RANGES (the API stays private on the VM)"
  "${G[@]}" compute firewall-rules create allow-it-ticket-console --allow tcp:8501 \
    --target-tags it-ticket-console --source-ranges "$SOURCE_RANGES"
fi

echo "==> bundling code, config, built data and .env"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
tar -C "$ROOT" --exclude=./.git --exclude=./.venv --exclude='__pycache__' --exclude=./reports -czf "$TMP/it-ticket.tgz" .
[ -f "$ROOT/.env" ] || echo "   note: no .env, so DeepSeek is off on the VM (matches/escalations still work)"

echo "==> waiting for SSH"
for i in $(seq 1 30); do
  "${G[@]}" compute ssh "$VM" --zone "$ZONE" --command true >/dev/null 2>&1 && break
  [ "$i" = 30 ] && { echo "SSH not reachable"; exit 1; }
  sleep 10
done

echo "==> uploading and installing (first run ~5-10 min)"
"${G[@]}" compute scp --zone "$ZONE" "$TMP/it-ticket.tgz" "$ROOT/deploy/remote_setup.sh" "$VM":~/
"${G[@]}" compute ssh "$VM" --zone "$ZONE" --command "sudo RESET_DATA=${RESET_DATA:-0} bash ~/remote_setup.sh"

IP="$("${G[@]}" compute instances describe "$VM" --zone "$ZONE" --format='get(networkInterfaces[0].accessConfigs[0].natIP)')"
echo
echo "Console: http://$IP:8501"
echo "Stop billing when done:  gcloud --project $PROJECT compute instances stop $VM --zone $ZONE"
