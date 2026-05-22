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
# prebuilt_internal.mk
#

include $(BUILD_SYSTEM)/base_rules.mk


$(LOCAL_BUILT_TARGET): PRIVATE_PREBUILT:=$(LOCAL_PATH)/$(firstword $(LOCAL_SRCS))

$(LOCAL_BUILT_TARGET): $(LOCAL_MODULE_MAKEFILE)
$(LOCAL_BUILT_TARGET): $(PRIVATE_PREBUILT)
$(LOCAL_MODULE): $(LOCAL_BUILT_TARGET)

$(LOCAL_BUILT_TARGET): $(PRIVATE_PREBUILT)
$(LOCAL_BUILT_TARGET):
	@echo "PREBUILT	$@"
	$(hide)mkdir -p $(dir $@)
	$(hide)cp -a $(PRIVATE_PREBUILT) $@

# vim:ft=make
#
