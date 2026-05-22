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

#define MVBSLOG_MODULE MVBSLOG_MODULE_DIAG_RECORDER

#include <core/core.h>
#include <diag/diag.h>
#include <messages/message_receiver.h>
#include <messages/message_factory.h>
#include <mvbs/adapter/adapter.h>
#include <mvbs/utils/mm.h>
#include <mvbs/diag/recorder.h>
#include <mvbs/utils/time.h>

#define SOA_LOG_FLAG_FROM_READER   0x04
#define SOA_LOG_FLAG_FROM_WRITER   0x03

/* src_ip(2) + src_port(2) + dest_ip(2) + dest_port(2) + reid(4) + flag(1) */
#define SOA_LOG_EXTRA_DATA         13

enum {
	SOA_CMD_DISABLE		= 0,
	SOA_CMD_ENTRANCE	= 1,
	SOA_CMD_EXPORT		= 2,
	SOA_CMD_SUPER_DISABLE	= 3,
	SOA_CMD_MAX		= 4
};

#ifdef MVBS_DIAG_REQUEST_WRITER_ENABLE

struct recorder_cmd_info {
	const struct rtps_entity_id	*eid_entrance;
	const struct rtps_entity_id	*eid_export;
	const struct rtps_entity_id	*eid_disable;
	const struct rtps_entity_id	*eid_s_disable;
	uint16_t			entrance_count;
	uint16_t			export_count;
	uint16_t			disable_count;
	uint16_t			s_disable_count;
};

static bool cdr_serialize_recorder_cmd(struct mvbs_cdr *cdr, void *arg)
{
	struct recorder_cmd_info *cmd = (struct recorder_cmd_info *)arg;
	uint8_t item_size = sizeof(struct rtps_entity_id);

	if ((cmd->eid_entrance != NULL) && (cmd->entrance_count > 0)) {
		mcdr_serialize_uint16_t(cdr, SOA_CMD_ENTRANCE);
		mcdr_serialize_uint16_t(cdr, cmd->entrance_count);

		mcdr_serialize_array_uint8_t(cdr, (uint8_t *)cmd->eid_entrance,
						item_size * cmd->entrance_count);
	}

	if ((cmd->eid_export != NULL) && (cmd->export_count > 0)) {
		mcdr_serialize_uint16_t(cdr, SOA_CMD_EXPORT);
		mcdr_serialize_uint16_t(cdr, cmd->export_count);

		mcdr_serialize_array_uint8_t(cdr, (uint8_t *)cmd->eid_export,
						item_size * cmd->export_count);
	}

	if ((cmd->eid_disable != NULL) && (cmd->disable_count > 0)) {
		mcdr_serialize_uint16_t(cdr, SOA_CMD_DISABLE);
		mcdr_serialize_uint16_t(cdr, cmd->disable_count);

		mcdr_serialize_array_uint8_t(cdr, (uint8_t *)cmd->eid_disable,
						item_size * cmd->disable_count);
	}

	if ((cmd->eid_s_disable != NULL) && (cmd->s_disable_count > 0)) {
		mcdr_serialize_uint16_t(cdr, SOA_CMD_SUPER_DISABLE);
		mcdr_serialize_uint16_t(cdr, cmd->s_disable_count);

		mcdr_serialize_array_uint8_t(cdr, (uint8_t *)cmd->eid_s_disable,
						item_size * cmd->s_disable_count);
	}

	return true;
}

void mvbs_recorder_remote_control(const struct participant_proxy *ptcp_proxy,
				const struct rtps_entity_id *eid_entrance,
				uint16_t	entrance_count,
				const struct rtps_entity_id *eid_export,
				uint16_t	export_count,
				const struct rtps_entity_id *eid_disable,
				uint16_t	disable_count,
				const struct rtps_entity_id *eid_s_disable,
				uint16_t	s_disable_count,
				struct rtps_sn	*seq_num)
{
	struct recorder_cmd_info	cmd;
	struct participant		*ptcp;
	struct mvbs_cdr			*cdr;
	locator_t			*loc;

	if (ptcp_proxy == NULL) {
		pr_info("Ptcp_proxy is NULL.");
		return ;
	}

	if ((eid_entrance == NULL && entrance_count != 0) ||
	    (eid_disable == NULL && disable_count != 0) ||
		(eid_export == NULL && export_count != 0) ||
		(eid_s_disable == NULL && s_disable_count != 0) ||
		(entrance_count == 0 && disable_count == 0 && export_count == 0)) {
		pr_info("Invalid parameters for eid_enable or eid_disable.");
		return ;
	}

	cmd.s_disable_count	=	s_disable_count;
	cmd.disable_count	=	disable_count;
	cmd.entrance_count	=	entrance_count;
	cmd.export_count	=	export_count;
	cmd.eid_disable		=	eid_disable;
	cmd.eid_entrance	=	eid_entrance;
	cmd.eid_export		=	eid_export;
	cmd.eid_s_disable	=	eid_s_disable;

	ptcp = ptcp_proxy_get_ptcp(ptcp_proxy);

	cdr = ptcp_get_tx_buffer(ptcp);
	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	rtps_msg_add_submsg_data_wrap(cdr,
					(uint16_t)EXTRA_FLAGS_RECORDER_CMD,
					seq_num,
					&ENTITYID_DIAG_REQUEST_WRITER,
					&ENTITYID_DIAG_REQUEST_READER,
					cdr_serialize_recorder_cmd,
					&cmd);

	loc = ptcp_proxy_get_meta_uc_loc(ptcp_proxy);
	rtps_sn_increase(seq_num);

	int32_t ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
					mcdr_buffer_length(cdr), loc,
					false);
	if (ret != 0) {
		pr_err(ERR_INVALID, "Failed to send cmd of soa_log, cdr size is %llu",
		mcdr_buffer_length(cdr));
	}
}
#else
void mvbs_recorder_remote_control(const struct participant_proxy *ptcp_proxy,
				  const struct rtps_entity_id *eid_entrance,
				  uint16_t	entrance_count,
				  const struct rtps_entity_id *eid_export,
				  uint16_t	export_count,
				  const struct rtps_entity_id *eid_disable,
				  uint16_t	disable_count,
				  const struct rtps_entity_id *eid_s_disable,
				  uint16_t	s_disable_count,
				  struct rtps_sn *seq_num)
{
	(void)ptcp_proxy;
	(void)eid_entrance;
	(void)entrance_count;
	(void)eid_export;
	(void)export_count;
	(void)eid_disable;
	(void)disable_count;
	(void)eid_s_disable;
	(void)s_disable_count;
	(void)seq_num;
}
#endif

#ifdef MVBS_DIAG_REQUEST_READER_ENABLE
static void process_writer_command(mvbs_writer_t *w, int soa_cmd)
{
	switch (soa_cmd) {
	case SOA_CMD_DISABLE:
		writer_record_disable(w);
		break;
	case SOA_CMD_ENTRANCE:
		writer_record_entrance_enable(w);
		break;
	case SOA_CMD_EXPORT:
		writer_record_export_enable(w);
		break;
	case SOA_CMD_SUPER_DISABLE:
		writer_record_super_disable_enable(w);
		break;
	default:
		pr_err(ERR_FAULT, "Unknown command for writer: %d.\n", soa_cmd);
		break;
	}
}

static void process_reader_command(mvbs_reader_t *r, int soa_cmd)
{
	switch (soa_cmd) {
	case SOA_CMD_DISABLE:
		reader_record_disable(r);
		break;
	case SOA_CMD_ENTRANCE:
		reader_record_entrance_enable(r);
		break;
	case SOA_CMD_EXPORT:
		reader_record_export_enable(r);
		break;
	case SOA_CMD_SUPER_DISABLE:
		reader_record_super_disable_enable(r);
		break;
	default:
		pr_err(ERR_FAULT, "Unknown command for reader: %d.\n", soa_cmd);
		break;
	}
}

static uint64_t entity_recorder_process(struct participant *ptcp,
					struct rtps_entity_id *eid,
					uint16_t count, int soa_cmd,
					const uint8_t *data_end)
{
	mvbs_writer_t *w;
	mvbs_reader_t *r;
	uint64_t eid_bitmap = 0;

	for (uint16_t i = 0; i < count; i++) {
		eid_bitmap = eid_bitmap << 1;
		switch (eid->entity_kind) {
		case USER_DEFINED_WRITER_WITHOUT_KEY:
			w = ptcp_get_writer_with_eid(ptcp, *eid);
			if (w) {
				writer_set_configure(w, (uint8_t)soa_cmd);
				process_writer_command(w, soa_cmd);

				eid_bitmap |= 1;
			}
			break;

		case USER_DEFINED_READER_WITHOUT_KEY:
			r = ptcp_get_reader_with_eid(ptcp, *eid);
			if (r) {
				reader_set_configure(r, (uint8_t)soa_cmd);
				process_reader_command(r, soa_cmd);

				eid_bitmap |= 1;
			}
			break;

		default:
			pr_err(ERR_INVALID, "Unknown entity_kind: %d.",
			       eid->entity_kind);
			break;
		}

		if ((uint8_t *)(eid + 1) <= data_end) {
			eid++;
		} else {
			pr_err(ERR_OVERFLOW, "Eid is over data_end.");
			return eid_bitmap;
		}
	}

	return eid_bitmap;
}

uint64_t recorder_request_on_data(struct participant *ptcp, const uint8_t *data,
				uint16_t size, uint16_t *total_count)
{
	struct		rtps_entity_id *eid;
	uint16_t	*cmd_type;
	uint16_t	*entity_cnt;
	uint64_t	eid_bit_map = 0;
	uint16_t	pre_cnt = 0;

	cmd_type = (uint16_t *)data;
	entity_cnt = cmd_type + 1;
	eid = (struct rtps_entity_id *)(entity_cnt + 1);

	while ((uint8_t *)cmd_type < data + size) {
		eid_bit_map = eid_bit_map << pre_cnt;

		if (*cmd_type == SOA_CMD_ENTRANCE ||
		    *cmd_type == SOA_CMD_EXPORT ||
		    *cmd_type == SOA_CMD_DISABLE ||
		    *cmd_type == SOA_CMD_SUPER_DISABLE) {
			eid_bit_map |= entity_recorder_process(
				ptcp, eid, *entity_cnt, *cmd_type, data + size);
			*total_count += *entity_cnt;
		}

		pre_cnt = *entity_cnt;
		cmd_type = (uint16_t *)(eid + *entity_cnt);
		entity_cnt = cmd_type + 1;
		eid = (struct rtps_entity_id *)(entity_cnt + 1);
	}
	return eid_bit_map;
}
#else
uint64_t recorder_request_on_data(struct participant *ptcp, uint8_t *data,
				  uint16_t size, uint16_t *total_count)
{
	(void)ptcp;
	(void)data;
	(void)size;
	(void)total_count;

	return 0;
}
#endif

#ifdef MVBS_DIAG_REPLY_WRITER_ENABLE
static const uint16_t recorder_extra_flag = EXTRA_FLAGS_RECORDER_DATA;

static uint16_t get_app_id_from_ip(const uint8_t *addr)
{
	if (addr == NULL) {
		return 0;
	}

	return ((uint16_t)(addr[2]) << 8) | (uint16_t)(addr[3]);
}

struct reply_data_info {
	uint64_t	eid_bit_map;
	uint16_t	size;
	uint16_t	total_count;
	const uint8_t	*data;
};

static bool recorder_reply_request(mvbs_cdr_t *cdr, void *arg)
{
	struct reply_data_info *cmd_reply = (struct reply_data_info *)arg;

	mcdr_serialize_array_uint8_t(cdr, cmd_reply->data, cmd_reply->size);
	mcdr_serialize_uint16_t(cdr, cmd_reply->total_count);
	mcdr_serialize_array_uint8_t(cdr, (uint8_t *)&cmd_reply->eid_bit_map, 8);

	return true;
}

int32_t recorder_cmd_reply_send_data(struct participant *ptcp,
				const uint8_t *data,
				uint16_t size,
				uint64_t eid_bit_map,
				uint16_t total_count)
{
	mvbs_cdr_t	*cdr;
	int32_t		ret;

	struct reply_data_info cmd_reply;

	if (ptcp == NULL) {
		pr_err(ERR_INVALID, "Invalid parameters.");
		return -ERR_INVALID;
	}

	if (ptcp->recorder_proxy == NULL) {
		pr_err(ERR_INVALID, "No remote recorder proxy.");
		return -ERR_INVALID;
	}

	cdr = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	cmd_reply.data = data;
	cmd_reply.size = size;
	cmd_reply.eid_bit_map = eid_bit_map;
	cmd_reply.total_count = total_count;

	ret = diag_reply_send_data(ptcp, ptcp->recorder_proxy,
				   EXTRA_FLAGS_RECORDER_CMD,
				   recorder_reply_request, &cmd_reply);
	if (ret != 0) {
		pr_err(ERR_INVALID, "Failed to send cmd reply.");
	}

	return ret;
}

int32_t recorder_writer_soalog_send_data(struct participant *ptcp, mvbs_cdr_t *cdr,
				struct writer_cache_change *wcc, locator_t *loc,
				mvbs_writer_t *w, struct reader_proxy *proxy,
				uint32_t submessage_header_offset)
{
	locator_t		self_loc;
	locator_t 		*meta_uc_loc;
	int32_t			ret;
	uint16_t 		destAddr;
	uint16_t 		srcAddr;
	uint16_t 		src_port;
	uint16_t 		dest_port;
	uint8_t 		flag;
	struct mvbs_cdr		cdr_soa;

	if (ptcp == NULL || cdr == NULL || wcc == NULL || loc == NULL) {
		pr_err(ERR_INVALID, "Invalid parameters.");
		return -ERR_INVALID;
	}

	if (ptcp->recorder_proxy == NULL) {
		pr_debug("No remote recorder proxy.");
		return -ERR_INVALID;
	}

	destAddr = get_app_id_from_ip(loc->ipv4_addr);
	dest_port = loc->port;

	ret = ptcp_get_locator(ptcp, &self_loc, LOC_USER_UC, 0);
	if (ret != 0) {
		return ret;
	}

	srcAddr  = get_app_id_from_ip(self_loc.ipv4_addr);
	src_port = self_loc.port;

	flag = SOA_LOG_FLAG_FROM_WRITER;

	struct rtps_entity_id reader_id = proxy->eid;

	mcdr_copy_buffer(&cdr_soa, cdr);

	mcdr_buffer_append_data(&cdr_soa, &srcAddr, sizeof(uint16_t));
	mcdr_buffer_append_data(&cdr_soa, &src_port, sizeof(uint16_t));
	mcdr_buffer_append_data(&cdr_soa, &destAddr, sizeof(uint16_t));
	mcdr_buffer_append_data(&cdr_soa, &dest_port, sizeof(uint16_t));

	mcdr_buffer_append_data(&cdr_soa, &reader_id, sizeof(uint32_t));
	mcdr_buffer_append_data(&cdr_soa, &flag, sizeof(uint8_t));

	int32_t extra_flag_offset = submessage_header_offset + 4;

	mcdr_fill_buffer_with_offset(&cdr_soa, extra_flag_offset + 4,
				     (void *)&ENTITYID_DIAG_REPLY_READER,
				     sizeof(rtps_entity_id_t));

	mcdr_fill_buffer_with_offset(&cdr_soa, extra_flag_offset,
				     (void *)&recorder_extra_flag,
				     sizeof(uint16_t));

	meta_uc_loc = ptcp_proxy_get_meta_uc_loc(ptcp->recorder_proxy);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(&cdr_soa),
				  mcdr_buffer_length(&cdr_soa), meta_uc_loc, false);

	ptcp->send_record_cnt++;

	if (ret != 0) {
		pr_debug("Writer [%s] failed to send soa log, buffer size is %u",
			writer_get_typename(w), mcdr_buffer_length(&cdr_soa));
	}
	return ret;
}

int32_t recorder_reader_soalog_send_data(struct participant *ptcp,
				struct participant_proxy *ptcp_proxy,
				struct message_processing_info *pmsg_info,
				uint8_t *data_start_ptr,
				uint16_t data_size,
				mvbs_reader_t *r)
{
	(void)r;
	locator_t	self_loc;
	locator_t	*loc;
	locator_t	*src_loc;
	int32_t		ret;
	uint16_t 	destAddr;
	uint16_t 	srcAddr;
	uint16_t 	src_port;
	uint16_t 	dest_port;
	uint8_t 	flag;
	uint16_t	soa_log_size;

	if (ptcp == NULL || ptcp_proxy == NULL || pmsg_info == NULL || data_start_ptr == NULL) {
		pr_err(ERR_INVALID, "Invalid parameters.");
		return -ERR_INVALID;
	}

	if (ptcp->recorder_proxy == NULL) {
		pr_debug("No remote recorder proxy.");
		return -ERR_INVALID;
	}

	loc = ptcp_proxy_get_meta_uc_loc(ptcp->recorder_proxy);
	src_loc = ptcp_proxy_get_user_uc_loc(ptcp_proxy);

	ret = ptcp_get_locator(ptcp, &self_loc, LOC_USER_UC, 0);
	if (ret != 0) {
		return ret;
	}

	destAddr  = get_app_id_from_ip(self_loc.ipv4_addr);
	dest_port = self_loc.port;

	srcAddr   = get_app_id_from_ip(src_loc->ipv4_addr);
	src_port  = src_loc->port;

	flag = SOA_LOG_FLAG_FROM_READER;

	mvbs_memcpy(data_start_ptr + data_size, &srcAddr, sizeof(uint16_t));
	mvbs_memcpy(data_start_ptr + data_size + sizeof(uint16_t), &src_port,
			sizeof(uint16_t));
	mvbs_memcpy(data_start_ptr + data_size + sizeof(uint32_t), &destAddr,
			sizeof(uint16_t));
	mvbs_memcpy(data_start_ptr + data_size + sizeof(uint32_t) + sizeof(uint16_t),
		    &dest_port, sizeof(uint16_t));

	mvbs_memcpy(data_start_ptr + data_size + sizeof(uint64_t), data_start_ptr - 8 - 8,
		    sizeof(uint32_t));
	mvbs_memcpy(data_start_ptr + data_size + sizeof(uint64_t) + sizeof(uint32_t), &flag,
		    sizeof(uint8_t));

	mvbs_memcpy(data_start_ptr - 8 - 8, &ENTITYID_DIAG_REPLY_READER,
		    sizeof(rtps_entity_id_t));
	mvbs_memcpy(data_start_ptr - 8 - 8 - 4, &recorder_extra_flag,
		    sizeof(uint16_t));

	mvbs_memcpy((uint8_t *)pmsg_info->data + 8, &ptcp->guid_prefix, sizeof(rtps_guid_prefix_t));

	soa_log_size = data_start_ptr - pmsg_info->data + data_size + SOA_LOG_EXTRA_DATA;

	if (soa_log_size > MVBS_UDP_RXBUFSIZE) {
		pr_err(ERR_NOMEM,
		       "Reader failed to send soa log: insufficient buffer space.");
		return -ERR_NOMEM;
	}

	ptcp->send_record_cnt++;

	return ptcp_send_buffer_to(ptcp, pmsg_info->data, soa_log_size, loc,
				   false);
}
#else
int32_t recorder_cmd_reply_send_data(struct participant *ptcp,
				uint8_t *data, uint16_t size,
				uint64_t eid_bit_map, uint16_t total_count)
{
	(void)ptcp;
	(void)data;
	(void)size;
	(void)eid_bit_map;
	(void)total_count;

	return 0;
}

int32_t recorder_writer_soalog_send_data(struct participant *ptcp,
				struct mvbs_cdr *cdr,
				struct writer_cache_change *wcc,
				locator_t *loc,
				mvbs_writer_t *w,
				uint32_t submessage_header_offset)
{
	(void)ptcp;
	(void)cdr;
	(void)wcc;
	(void)loc;
	(void)w;
	(void)submessage_header_offset;

	return 0;
}

int32_t recorder_reader_soalog_send_data(struct participant *ptcp,
				struct participant_proxy *ptcp_proxy,
				struct message_processing_info *pmsg_info,
				uint8_t *data_start_ptr,
				uint16_t data_size,
				mvbs_reader_t *r)
{
	(void)ptcp;
	(void)pmsg_info;
	(void)data_start_ptr;
	(void)ptcp_proxy;
	(void)data_size;
	(void)r;

	return 0;
}
#endif

#ifdef MVBS_DIAG_REPLY_READER_ENABLE
#include <stdlib.h>

#pragma weak mvbs_recorder_on_reply_available
void mvbs_recorder_on_reply_available(void *data, uint16_t size,
					struct participant_proxy *ptcp_proxy)
{
	(void)data;
	(void)size;
	(void)ptcp_proxy;
}

void recorder_cmd_reply_on_data(const struct buildin_reader *r,
			struct participant_proxy *ptcp_proxy,
			const struct submessage_data *msg,
			const struct submessage_data_extra *extra)
{
	(void)r;
	(void)ptcp_proxy;
	(void)msg;

	if (extra == NULL || extra->data == NULL || extra->size == 0)
	{
		pr_info("No extra data in cmd reply.");
		return;
	}
	uint8_t *reply_info = (uint8_t *)malloc(extra->size);

	mvbs_memcpy(reply_info, (void *)(extra->data), extra->size);
	mvbs_recorder_on_reply_available((void *)reply_info, extra->size, ptcp_proxy);
}

#pragma weak mvbs_recorder_on_data_available
void mvbs_recorder_on_data_available(struct soa_message_info *data)
{
	(void)data;
}

void recorder_soalog_reply_on_data(const struct buildin_reader *r,
			struct participant_proxy *ptcp_proxy,
			const struct submessage_data *msg,
			const struct submessage_data_extra *extra)
{
	(void)r;
	(void)ptcp_proxy;
	(void)msg;

	struct mvbs_cdr		cdr;
	struct rtps_guid	guid;
	struct mvbs_time	mvbs_ts_now;
	struct rtps_time	vbs_ts_now;
	const uint8_t 		*data_start_pos = NULL;
	struct soa_message_info *soa_info = NULL;
	uint16_t		data_size = 0;

	if (extra == NULL || extra->data == NULL || extra->size == 0)
	{
		pr_info("No extra data in cmd reply.");
		return;
	}
	mcdr_init_buffer(&cdr, extra->data, extra->size);
	if ((msg->header.flags & (uint8_t)FLAG_INLINE_QOS) != 0U) {
		(void)cdr_deserialize_inlineqos(&cdr, &guid);
	}

	data_start_pos = mcdr_get_buffer_iter(&cdr);
	data_size = mcdr_buffer_remaining(&cdr);

	soa_info = malloc(sizeof(struct soa_message_info));
	const uint8_t *meta_data_pos = data_start_pos + data_size;

	mvbs_memcpy(&(soa_info->src_app), meta_data_pos, sizeof(uint16_t));
	meta_data_pos += sizeof(uint16_t);
	mvbs_memcpy(&(soa_info->src_port), meta_data_pos, sizeof(uint16_t));
	meta_data_pos += sizeof(uint16_t);
	mvbs_memcpy(&(soa_info->dst_app), meta_data_pos, sizeof(uint16_t));
	meta_data_pos += sizeof(uint16_t);
	mvbs_memcpy(&(soa_info->dst_port), meta_data_pos, sizeof(uint16_t));
	meta_data_pos += sizeof(uint16_t);
	mvbs_memcpy(&(soa_info->weid),
			extra->data - sizeof(uint64_t) - sizeof(uint32_t),
			sizeof(struct rtps_entity_id));
	mvbs_memcpy(&(soa_info->reid), meta_data_pos, sizeof(struct rtps_entity_id));
	meta_data_pos += sizeof(struct rtps_entity_id);
	mvbs_memcpy(&(soa_info->type), meta_data_pos, sizeof(uint8_t));
	meta_data_pos += sizeof(uint8_t);

	soa_info->data = (uint8_t *)malloc(data_size);
	if (soa_info->data == NULL) {
		pr_warn("Memory allocation for soa_info->data failed!");
		free(soa_info);
		return;
	}

	soa_info->data_size = data_size;
	mvbs_memcpy(soa_info->data, data_start_pos, data_size);
	mvbs_get_time(&mvbs_ts_now.seconds, &mvbs_ts_now.nanosec);
	vbs_ts_now = mvbs_time_convert_to_rtps_time(&mvbs_ts_now);

	soa_info->timestamp = rtps_time_to_uint64(&vbs_ts_now);
	soa_info->seq_num = (uint64_t)rtps_sn_to_int64(&msg->writer_sn);
	soa_info->proxy_guid = ptcp_proxy->guid;
	soa_info->vbs_version = ptcp_proxy->vbs_version;

	pr_debug("ptcp name=%s ,soa_info: src_app=%hu, dst_app=%hu, weid=%hu, "
		"vbs_version=%u, data=%p, data_size=%hu, seq_num=%llu, "
		"timestamp=%lld\n", extra->ptcp->attr->name, soa_info->src_app,
		soa_info->dst_app,
		soa_info->weid,
		soa_info->vbs_version,
		soa_info->data,
		soa_info->data_size,
		(unsigned long long)soa_info->seq_num,
		(long long)soa_info->timestamp);

	mvbs_recorder_on_data_available(soa_info);
}

#else
void recorder_cmd_reply_on_data(const struct buildin_reader *r,
			struct participant_proxy *ptcp_proxy,
			const struct submessage_data *msg,
			const struct submessage_data_extra *extra)
{
	(void)r;
	(void)ptcp_proxy;
	(void)msg;
	(void)extra;

	return;
}

void recorder_soalog_reply_on_data(const struct buildin_reader *r,
			struct participant_proxy *ptcp_proxy,
			const struct submessage_data *msg,
			const struct submessage_data_extra *extra)
{
	(void)r;
	(void)ptcp_proxy;
	(void)msg;
	(void)extra;

	return;
}

#endif // MVBS_DIAG_REPLY_READER_ENABLE

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
