#!/usr/bin/env bash
# Container post-create: fix the statusline path, then build the simulator.
set -euo pipefail

settings=/home/dev/.claude/settings.json

# The container-local settings.json is seeded (cp -n) from the host's
# ~/.claude/settings.json, which was authored on macOS with an absolute
# /Users/<user>/.claude/... statusline path that does not exist in the
# container. Rewrite it to the in-container config path. Idempotent: on a
# rebuild the path is already correct and this is a no-op.
if [ -f "$settings" ] && jq -e . "$settings" >/dev/null 2>&1; then
  fixed=$(jq '.statusLine.command = "sh /home/dev/.claude/statusline-command.sh"' "$settings")
  # In-place truncate-and-write: settings.json is a single-file bind mount,
  # so a temp-file rename (sed -i, mv) onto it would fail. Shell '>' truncates
  # the existing inode instead.
  printf '%s\n' "$fixed" > "$settings"
fi

# Quartus remote-build access: the dedicated keypair lives on the host under
# ~/.claude-state/gpu-sim/ssh and is bind-mounted read-only at ~/.ssh-host.
# Copy it into ~/.ssh rather than mounting there directly: ssh refuses a private
# key whose mode is not 0600, and the mount's mode comes from the host.
# Idempotent: re-copying on a rebuild just overwrites with identical content.
if [ -d /home/dev/.ssh-host ]; then
  mkdir -p /home/dev/.ssh
  chmod 700 /home/dev/.ssh
  cp /home/dev/.ssh-host/id_ed25519 /home/dev/.ssh/quartus_vm
  chmod 600 /home/dev/.ssh/quartus_vm
  # Seeded from the host so the first connection needs no interactive prompt.
  cp /home/dev/.ssh-host/known_hosts /home/dev/.ssh/known_hosts 2>/dev/null || true
  cat > /home/dev/.ssh/config <<'SSHCFG'
Host quartus-vm
    HostName ubuntu-linux-2404.local
    User parallels
    IdentityFile ~/.ssh/quartus_vm
    IdentitiesOnly yes
    StrictHostKeyChecking accept-new
SSHCFG
  chmod 600 /home/dev/.ssh/config
fi

# Claude desktop app SSH access (see the "SSH server" block in the Dockerfile).
# The host key and the desktop client's public key live on the host under
# ~/.claude-state/gpu-sim/sshd, bind-mounted read-only at ~/.sshd-host. sshd
# requires a root-owned 0600 host key and a user-owned authorized_keys, which
# the mount cannot provide, so install copies. The client private key stays on
# the host (~/.claude-state/gpu-sim/desktop-client).
if [ -d /home/dev/.sshd-host ]; then
  sudo install -o root -g root -m 600 /home/dev/.sshd-host/ssh_host_ed25519_key /etc/ssh/ssh_host_ed25519_key
  mkdir -p /home/dev/.ssh
  chmod 700 /home/dev/.ssh
  install -m 600 /home/dev/.sshd-host/authorized_keys /home/dev/.ssh/authorized_keys
fi

# Build the simulator.
rm -rf build
cmake -B build
cmake --build build -j"$(nproc)"
