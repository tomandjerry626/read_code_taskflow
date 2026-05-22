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

#ifndef MVBS_H
#define MVBS_H

#include <mvbs/base_type.h>

#define	MVBS_VERSION_MAJOR		2
#define	MVBS_VERSION_MINOR		3
#define	MVBS_VERSION_EXTRA		1
#define	MVBS_VERSION_PATCH		006

#define MVBS_STRINGIFY(s)		#s
#define MVBS_TOSTRING(s)		MVBS_STRINGIFY(s)

#define MVBS_VERSION_STRING		MVBS_TOSTRING(MVBS_VERSION_MAJOR) "."	\
					MVBS_TOSTRING(MVBS_VERSION_MINOR) "."	\
					MVBS_TOSTRING(MVBS_VERSION_EXTRA) "-"	\
					MVBS_TOSTRING(MVBS_VERSION_PATCH)


#define MVBS_VENDOR_ID_HIGH		0x0F
#define MVBS_VENDOR_ID_LOW		0x02

struct participant;

/* FIXME: These interfacs may be update in the future */
bool mvbs_recv_should_rework(struct participant *ptcp);

int32_t mvbs_get_udp_rx_buffer_unuse_size(struct participant *ptcp);
int32_t mvbs_get_local_rx_buffer_unuse_size(struct participant *ptcp);
int32_t mvbs_get_local_rx_buffer_total_size(struct participant *ptcp);

#endif
