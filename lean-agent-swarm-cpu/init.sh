#!/bin/bash
# Workspace init script for this recipe (pass with: --init-script "$(cat init.sh)").
# Installs and starts sshd plus the few tools the recipe needs; safe to run on every start.
set -e
export DEBIAN_FRONTEND=noninteractive
if [ ! -x /usr/sbin/sshd ] || ! command -v zstd >/dev/null || ! command -v git >/dev/null; then
    apt-get update -qq
    apt-get install -y -qq openssh-server ca-certificates curl git build-essential zstd
fi
install -d -m 0755 /run/sshd
ssh-keygen -A
/usr/sbin/sshd -t -o PasswordAuthentication=no -o PermitRootLogin=prohibit-password
if command -v supervisorctl >/dev/null && supervisorctl start sshd; then
    :
else
    /usr/sbin/sshd -o PasswordAuthentication=no -o PermitRootLogin=prohibit-password
fi
