###############################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
###############################################################################
pushd ../../../../
python3 ./script/test/apppaltest.py -y -nonreboot worklocal/tvmrelay_deploy/arm_build/main.elf > ./applog 2>&1
popd