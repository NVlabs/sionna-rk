##
## SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
## SPDX-License-Identifier: Apache-2.0
##

GPU=
ifdef gpus
    GPU=--gpus=$(gpus)
endif
export GPU

.PHONY: doc prepare-system sionna-rk build-gnb build-plugins

prepare-system:
	./scripts/configure-system.sh
	./scripts/build-custom-kernel.sh
	./scripts/install-custom-kernel.sh
	echo "Reboot before continuing the installation."

sionna-rk:
	@# Internal repository: OAI is a submodule. Initialize it once.
	@if [ -f .gitmodules ] && [ ! -e ext/openairinterface5g/.git ]; then git submodule update --init ext/openairinterface5g; fi
	@# Reuse an existing OAI checkout instead of cloning and patching again.
	./scripts/quickstart-oai.sh $$([ ! -e ext/openairinterface5g/.git ] || echo --use-existing)
	@if [ ! -d config ]; then ./scripts/generate-configs.sh; fi
	./plugins/common/build_all_plugins.sh --host
	./plugins/common/build_all_plugins.sh --container

build-gnb:
	./scripts/build-oai-images.sh --debug ext/openairinterface5g

build-plugins:
	./plugins/common/build_all_plugins.sh --host
	./plugins/common/build_all_plugins.sh --container

doc: FORCE
	cd doc && ./build_docs.sh

test:
	./plugins/common/build_all_plugins.sh --host
	./plugins/common/build_all_plugins.sh --container
	./plugins/testing/run_all_tests.sh --host

FORCE:
