#!/usr/bin/env bash
# Automated Ubuntu 24.04 LTS Vultr VM bootstrap for DermaAI (Next.js + FastAPI + Caddy + 2GB Swap)
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/skin-lesion-classifier}"
PUBLIC_IP="$(curl -4 -fsS https://icanhazip.com || hostname -I | awk '{print $1}')"
SITE_DOMAIN="${1:-}"

echo "==> [1/6] Configuring 2 GB swapfile (OOM protection for PyTorch on 4 GB Vultr VM)..."
if ! swapon --show | grep -q '/swapfile'; then
    fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048
    chmod 600 /swapfile
    mkswap /swapfile
    swapon /swapfile
    grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

echo "==> [2/6] Installing system packages (Python, Node.js 22, Caddy, OpenCV libs)..."
apt-get update -y
apt-get install -y curl git rsync python3-venv python3-pip libglib2.0-0 libgl1 debian-keyring debian-archive-keyring apt-transport-https

if ! command -v node >/dev/null 2>&1; then
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
    apt-get install -y nodejs
fi

if ! command -v caddy >/dev/null 2>&1; then
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | tee /etc/apt/sources.list.d/caddy-stable.list
    apt-get update -y && apt-get install -y caddy
fi

echo "==> [3/6] Creating .env in ${APP_DIR}..."
cd "${APP_DIR}"
if [ ! -f .env ]; then
    if [ -n "${SITE_DOMAIN}" ]; then
        cat > .env <<EOF
DERMAAI_SITE_ADDRESS=${SITE_DOMAIN}
DERMAAI_ALLOWED_ORIGINS=https://${SITE_DOMAIN},http://${SITE_DOMAIN},http://${PUBLIC_IP},http://localhost:3000
DERMAAI_COOKIE_SECURE=true
DERMAAI_ENV=production
EOF
    else
        cat > .env <<EOF
DERMAAI_SITE_ADDRESS=:80
DERMAAI_ALLOWED_ORIGINS=http://${PUBLIC_IP},http://localhost:3000,http://127.0.0.1:3000
DERMAAI_COOKIE_SECURE=false
DERMAAI_ENV=production
EOF
    fi
fi

echo "==> [4/6] Setting up Python virtual environment & CPU PyTorch..."
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1.0" "torchvision>=0.16.0"
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=False)"
.venv/bin/python scripts/seed_demo_data.py

echo "==> [5/6] Building Next.js production frontend..."
cd "${APP_DIR}/frontend"
npm ci
npm run build

echo "==> [6/6] Installing systemd services and configuring Caddy..."
cp "${APP_DIR}/deploy/systemd/dermaai-api.service" /etc/systemd/system/
cp "${APP_DIR}/deploy/systemd/dermaai-web.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now dermaai-api.service
systemctl enable --now dermaai-web.service

CADDY_ADDR="${SITE_DOMAIN:-:80}"
cat > /etc/caddy/Caddyfile <<EOF
${CADDY_ADDR} {
    request_body {
        max_size 22MB
    }
    encode zstd gzip
    reverse_proxy 127.0.0.1:3000
}
EOF
systemctl reload caddy || systemctl restart caddy

if command -v ufw >/dev/null 2>&1 && ufw status | grep -q "Status: active"; then
    echo "==> Opening HTTP (80) and HTTPS (443) in UFW firewall..."
    ufw allow 80/tcp
    ufw allow 443/tcp
fi

echo "=================================================================="
echo "DermaAI deployed and running!"
if [ -n "${SITE_DOMAIN}" ]; then
    echo "URL: https://${SITE_DOMAIN}"
else
    echo "URL: http://${PUBLIC_IP}"
fi
echo "=================================================================="
