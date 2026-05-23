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

#ifndef MVBS_CORE_DIAG_RECORDER_H
#define MVBS_CORE_DIAG_RECORDER_H

#include <mvbs/errno.h>
#include <discovery/sddp.h>

struct writer_cache_change;

uint64_t recorder_request_on_data(struct participant *ptcp,
			      uint8_t *data, uint16_t size, uint16_t *total_count);

int32_t recorder_cmd_reply_send_data(struct participant *ptcp,
				uint8_t *data, uint16_t size, uint64_t eid_bit_map,
				uint16_t total_count);

int32_t recorder_writer_soalog_send_data(struct participant *ptcp,
				struct mvbs_cdr *cdr,
				struct writer_cache_change *wcc,
				locator_t *loc,
				mvbs_writer_t *w,
				struct reader_proxy *proxy,
				uint32_t submessage_header_offset);

int32_t recorder_reader_soalog_send_data(struct participant *ptcp,
				struct participant_proxy *ptcp_proxy,
				struct message_processing_info *pmsg_info,
				uint8_t *data_start_ptr,
				uint16_t data_size,
				mvbs_reader_t *r);

void recorder_cmd_reply_on_data(const struct buildin_reader *r,
			struct participant_proxy *ptcp_proxy,
			const struct submessage_data *msg,
			const struct submessage_data_extra *extra);

void recorder_soalog_reply_on_data(const struct buildin_reader *r,
			struct participant_proxy *ptcp_proxy,
			const struct submessage_data *msg,
			const struct submessage_data_extra *extra);

#endif
