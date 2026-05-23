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

#ifndef MVBS_CORE_SECURITY_AUTHTOKEN_H
#define MVBS_CORE_SECURITY_AUTHTOKEN_H

#include <mvbs/base_type.h>

struct participant;
struct participant_proxy;

void ptcp_proxy_authtoken_generate(struct participant_proxy *ptcp_proxy, struct participant *ptcp);

bool ptcp_proxy_authtoken_init(struct participant_proxy *ptcp_proxy, struct participant *ptcp);

uint32_t ptcp_proxy_authtoken_get(const struct participant_proxy *ptcp_proxy);

bool ptcp_proxy_authtoken_verify(const struct participant_proxy *ptcp_proxy, uint32_t authtoken);

bool ptcp_proxy_authtoken_is_ready(const struct participant_proxy *ptcp_proxy);

bool ptcp_proxy_authtoken_bypass(const struct rtps_entity_id *writer_id,
				 const struct rtps_entity_id *reader_id);

#endif
