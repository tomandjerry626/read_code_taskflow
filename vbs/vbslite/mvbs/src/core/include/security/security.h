/*
 * Copyright (c) 2025 Li Auto Inc. and its affiliates
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MVBS_CORE_SECURITY_H
#define MVBS_CORE_SECURITY_H

#include <mvbs/core.h>
#include <security/authtoken.h>

struct participant;
struct participant_proxy;
struct participant_attr;

#define PARTICIPANT_SECURITY_ATTRIBUTES_FLAG_IS_VALID		(0x1u << 31)
#define PARTICIPANT_SECURITY_ATTRIBUTES_MASK_DEFAULT		(0u)

int32_t ptcp_security_init(struct participant *ptcp);

uint32_t ptcp_security_get_mask(struct participant *ptcp);

uint32_t ptcp_security_get_mask_plugin(struct participant *ptcp);

static inline bool ptcp_security_is_enabled(const struct participant *ptcp)
{
	if (ptcp == NULL) {
		return false;
	}

	return ptcp->attr->security_enable == true;
}

static inline bool ptcp_security_is_enforced(const struct participant *ptcp)
{
	if (ptcp == NULL) {
		return false;
	}

	return ptcp->attr->security_enforced == true;
}

static inline bool ptcp_proxy_security_is_enabled(const struct participant_proxy *ptcp_proxy)
{
	if (ptcp_proxy == NULL) {
		return false; /* in case pdp call this method */
	}

	return (ptcp_proxy->security_mask & PARTICIPANT_SECURITY_ATTRIBUTES_FLAG_IS_VALID) != 0;
}

#endif
