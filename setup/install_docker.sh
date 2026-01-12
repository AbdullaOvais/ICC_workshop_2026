#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# ----------------------------------------
# Remove old or conflicting Docker packages
# ----------------------------------------
for pkg in docker.io docker-doc docker-compose docker-compose-v2 podman-docker containerd runc; do
    sudo apt-get remove -y $pkg || true
done

# ----------------------------------------
# Update package index and install prerequisites
# ----------------------------------------
sudo apt-get update
sudo apt-get install -y \
    ca-certificates \
    curl \
    gnupg \
    lsb-release

# ----------------------------------------
# Add Docker’s official GPG key
# ----------------------------------------
sudo install -m 0755 -d /etc/apt/keyrings

curl -fsSL https://download.docker.com/linux/ubuntu/gpg | \
    sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg

sudo chmod a+r /etc/apt/keyrings/docker.gpg

# ----------------------------------------
# Add Docker’s official APT repository
# ----------------------------------------
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
  https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

# ----------------------------------------
# Update package index with Docker repo
# ----------------------------------------
sudo apt-get update

# ----------------------------------------
# Install Docker Engine and plugins
# ----------------------------------------
sudo apt-get install -y \
    docker-ce \
    docker-ce-cli \
    containerd.io \
    docker-buildx-plugin \
    docker-compose-plugin

# ----------------------------------------
# Install dependencies for srsUE_4G
# ----------------------------------------
sudo apt-get install -y \
    build-essential \
    cmake \
    libfftw3-dev \
    libmbedtls-dev \
    libboost-program-options-dev \
    libconfig++-dev

# ----------------------------------------
# Verify Docker installation
# ----------------------------------------
sudo docker run --rm hello-world

# ----------------------------------------
# Add current user to docker group (no sudo needed later)
# ----------------------------------------
if ! getent group docker > /dev/null; then
    sudo groupadd docker
fi

sudo usermod -aG docker "$USER"

# ----------------------------------------
# Enable Docker services at boot
# ----------------------------------------
sudo systemctl enable docker.service
sudo systemctl enable containerd.service

# ----------------------------------------
# Final message
# ----------------------------------------
echo "Docker installation complete."
echo "Please log out and log back in for docker group changes to take effect."
