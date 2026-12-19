#!/usr/bin/env bash
# Download the RB-Y1 MuJoCo model used in the paper (rby1-sdk, Apache-2.0, Rainbow Robotics) into
# experiments/robotics/rby1-sdk. Pinned to commit 4497de1 (2025-09-25): later upstream commits change joint limits
# and inertias of the model.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=4497de1
if [ ! -d rby1-sdk ]; then
  git clone --filter=blob:none --no-checkout https://github.com/RainbowRobotics/rby1-sdk.git rby1-sdk
fi
cd rby1-sdk
git sparse-checkout set models/rby1a/mujoco
git checkout --quiet "$COMMIT"
echo "Model ready: $(pwd)/models/rby1a/mujoco/model.xml"
