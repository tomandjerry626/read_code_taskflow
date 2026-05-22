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

#include <mvbs/sections/start_sec_code.h>
#include <mvbs/sections/start_sec_bss.h>
#include <mvbs/sections/start_sec_const.h>
#include <mvbs/sections/start_sec_data.h>

#define MVBSLOG_MODULE MVBSLOG_MODULE_PARTICIPANT

#include <core/core.h>
#include <mvbs/mvbs.h>

int32_t mvbs_get_udp_rx_buffer_unuse_size(struct participant *ptcp)
{
	return ptcp_udp_rx_buf_unuse_size(ptcp);
}

int32_t mvbs_get_local_rx_buffer_unuse_size(struct participant *ptcp)
{
	return ptcp_local_rx_buf_unuse_size(ptcp);
}

int32_t mvbs_get_local_rx_buffer_total_size(struct participant *ptcp)
{
	return ptcp_local_rx_buf_capacity(ptcp);
}

bool mvbs_recv_should_rework(struct participant *ptcp)
{
	return !ptcp_local_rx_buf_is_empty(ptcp);
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
