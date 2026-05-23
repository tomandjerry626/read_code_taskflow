# Copyright (c) 2025 Li Auto Inc. and its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#
# envsetup.mk
#

$(eval $(TARGET_PRODUCT_OPT))

TARGET_PRODUCT_UPPER:=$(shell echo $(TARGET_PRODUCT) | tr '[:lower:]' '[:upper:]' | tr '-' '_')

ifeq ($(strip $(TARGET_PRODUCT_DIR)),)
    $(error "Please lunch a valid product option for setup TARGET_PRODUCT_DIR'.")
endif

ifeq ($(strip $(TARGET_PRODUCT_MK)),)
    $(error "Please lunch a valid product option for setup TARGET_PRODUCT_MK'.")
endif

ifeq ($(wildcard $(TARGET_PRODUCT_DIR)/$(TARGET_PRODUCT_MK)),)
    $(error "'$(TARGET_PRODUCT_DIR)/$(TARGET_PRODUCT_MK)' doesn't exist.")
endif

.PHONY: help
help:
	@echo "Not ready now."

# vim:ft=make
#
