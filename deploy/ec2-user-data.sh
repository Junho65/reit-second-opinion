#!/bin/bash
# EC2(Ubuntu 24.04)를 처음 켤 때 root로 한 번 도는 준비 스크립트(user data). 앱은 받지 않고 실행 환경만 만든다.
#   aws ec2 run-instances ... --user-data file://deploy/ec2-user-data.sh
# 끝났는지는 서버에서 `cloud-init status --wait`로 보고, 기록은 /var/log/cloud-init-output.log에 남는다.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive

# 스왑 2GB: 메모리 4GB 중 앱이 약 1.9GB를 쓰고, 이미지를 빌드할 때(pip, npm) 잠깐 더 쓴다. 모자랄 때 프로세스가 죽지 않게 받쳐 둔다.
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
sysctl -w vm.swappiness=10
echo 'vm.swappiness=10' > /etc/sysctl.d/99-reit-swap.conf

# 컨테이너 로그가 디스크(16GB)를 채우지 않게 크기를 묶는다. Docker가 처음 뜨기 전에 둬야 기본값이 된다.
mkdir -p /etc/docker
cat > /etc/docker/daemon.json <<'JSON'
{
  "log-driver": "json-file",
  "log-opts": { "max-size": "10m", "max-file": "3" }
}
JSON

# Docker와 compose 플러그인(`docker compose`)은 Ubuntu 저장소의 꾸러미로 깐다.
apt-get update
apt-get install -y docker.io docker-compose-v2 git
systemctl enable --now docker
usermod -aG docker ubuntu

docker --version
docker compose version
touch /var/lib/reit-bootstrap-done
