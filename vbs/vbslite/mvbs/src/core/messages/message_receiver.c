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

#define MVBSLOG_MODULE MVBSLOG_MODULE_MSG_IN

#include <mvbs/utils/log.h>
#include <mvbs/rtps/message.h>
#include <messages/message_receiver.h>
#include <discovery/sddp.h>
#include <diag/recorder.h>
#include <qos/e2e.h>
#include <security/security.h>

#if RECV_VERBOSE || RTPS_GLOBAL_VERBOSE
#undef MVBSLOG_LEVEL
#define MVBSLOG_LEVEL MVBSLOG_VERB
#endif

static bool msg_recv_process_header(struct message_processing_info *pmsg_info,
				    struct message_receiver *receiver)
{
	if (!msg_des_header(pmsg_info, &receiver->rtps_hdr)) {
		return false;
	}

	pr_verb("[MessageReceiver]: Received others message.\n");

	if (receiver->rtps_hdr.protocol_version.major != PROTOCOLVERSION.major) {
		return false;
	}

	pmsg_info->next_pos += rtps_msg_hdr_size();

	return true;
}

static void reader_data_packing(struct reader_data *read_data,
				struct message_receiver *receiver,
				struct submessage_data *submsg_data,
				const uint8_t *pdata, uint16_t size)
{
	struct rtps_time *ts;

	read_data->ptcp_proxy	= receiver->ptcp_proxy;
	read_data->reader_id	= submsg_data->reader_id;
	read_data->writer_id	= submsg_data->writer_id;
	read_data->wproxy	= NULL;
	read_data->sn		= submsg_data->writer_sn;
	read_data->data		= pdata;
	read_data->size		= size;
	read_data->e2e_new	= &receiver->info_e2e;
	read_data->data_flags	= submsg_data->header.flags;

	if (!receiver->have_timestamp) {
		read_data->src_time.seconds = 0;
		read_data->src_time.nanosec = 0;

		return;
	}

	if (ptcp_proxy_is_vbslite(receiver->ptcp_proxy)) {
		read_data->src_time = receiver->info_ts;

		return;
	}

	ts = (struct rtps_time *)&receiver->info_ts;

	read_data->src_time = rtps_time_convert_to_mvbs_time(ts);
}

struct reader_recorder_request {
	mvbs_reader_t			*r;
	struct participant_proxy	*ptcp_proxy;
	struct message_processing_info	*pmsg_info;
	uint8_t				*data_addr;
	uint16_t			data_size;
};

static bool msg_recv_process_submsg_data(struct message_processing_info *pmsg_info,
					const struct submessage_header *psubmsg_hdr,
					struct message_receiver *receiver,
					struct reader_recorder_request *record_req)
{
	struct submessage_data		submsg_data;
	struct rtps_guid		writer_guid;
	mvbs_reader_t			*r;
	const uint8_t			*pdata;
	uint16_t			size;
	struct reader_data 		read_data;

	if (!msg_des_submsg_data(pmsg_info, psubmsg_hdr, &submsg_data)) {
		pr_warn("Receive a invalid data from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}

	pdata = msg_get_cur_pos(pmsg_info) + rtps_submsg_data_hdr_size();

	size = rtps_submsg_header_size() + submsg_data.header.length
					 - rtps_submsg_data_hdr_size();

	pr_verb("Received data message size %u\n", size);

	if (!ptcp_proxy_authtoken_bypass(&submsg_data.writer_id, &submsg_data.reader_id) &&
	    !ptcp_proxy_authtoken_verify(receiver->ptcp_proxy, receiver->info_authtoken)) {
		/* FIXME */
		pr_debug("data submessage verify authtoken fail");
		return false;
	}

	if (ptcp_dpde_on_data(receiver, &submsg_data, pdata, size)) {
		return true;
	}

	if (receiver->ptcp_proxy == NULL) {
		pr_debug("Fail to find ptcp proxy: " GUID_PREFIX_FMT,
			GUID_PREFIX_PARTS(receiver->rtps_hdr.ptcp_guid_prefix.id));

		return true;
	}

	if (rtps_entity_id_equal(&submsg_data.reader_id, &ENTITYID_UNKNOWN)) {
		pr_verb("Received ENTITYID_UNKNOWN readerID, searching for writer ID =\n");
		rtps_guid_print(&writer_guid);

		r = ptcp_get_reader_with_wproxy(receiver->ptcp,
						receiver->ptcp_proxy,
						submsg_data.writer_id);
	} else {
		r = ptcp_get_reader_with_eid(receiver->ptcp, submsg_data.reader_id);
	}

	if (r == NULL) {
		pr_debug("Couldn't find a reader with id: " ENTITY_ID_FMT,
				ENTITY_ID_PARTS(submsg_data.reader_id));
		return true;
	}

	receiver->ptcp->recv_user_data_cnt++;

	reader_received_sample_increase(r);

	reader_data_packing(&read_data, receiver, &submsg_data, pdata, size);

	reader_on_new_data(r, &read_data);

	record_req->r		= r;
	record_req->ptcp_proxy	= receiver->ptcp_proxy;
	record_req->pmsg_info	= pmsg_info;
	record_req->data_addr	= (uint8_t *)pdata;
	record_req->data_size	= size;

	return true;
}

static bool msg_recv_process_submsg_time(struct message_processing_info *pmsg_info,
					 const struct submessage_header *psubmsg_hdr,
					 struct message_receiver *receiver)
{
#ifndef MVBS_DES_TURBO
	(void)psubmsg_hdr;
	struct submessage_time submsg_time;

	if (!msg_des_submsg_time(pmsg_info, &submsg_time)) {
		pr_warn("Receive a invalid time submessage from %s",
					ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}

	receiver->have_timestamp = true;
	receiver->src_time = submsg_time.rtps_timestamp;
#else
	if (!msg_des_submsg_time_payload(pmsg_info, psubmsg_hdr, &receiver->info_ts)) {
		pr_warn("Receive a invalid time submessage from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}

	receiver->have_timestamp = true;

#endif

	return true;
}

static bool msg_recv_process_submsg_authtoken(struct message_processing_info *pmsg_info,
						struct message_receiver *receiver)
{
	struct submessage_authtoken submsg_authtoken;

#ifndef MVBS_DES_TURBO
	if (!msg_des_submsg_authtoken(pmsg_info, &submsg_authtoken)) {
		pr_warn("Receive a invalid authtoken submessage from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}
#else
	if (!msg_des_submsg_authtoken_payload(pmsg_info, &submsg_authtoken)) {
		pr_warn("Receive a invalid authtoken submessage from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}
#endif

	receiver->info_authtoken = submsg_authtoken.authtoken;

	return true;
}

static bool msg_recv_process_submsg_heartbeat(struct message_processing_info *pmsg_info,
					      struct message_receiver *receiver)
{
	bool				ret;
	struct submessage_heartbeat	submsg_hb;
	mvbs_reader_t			*r;

#ifndef MVBS_DES_TURBO
	if (!msg_des_submsg_heartbeat(pmsg_info, &submsg_hb)) {
		pr_warn("Receive a invalid heartbeat from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}
#else
	if (!msg_des_submsg_heartbeat_payload(pmsg_info, &submsg_hb)) {
		pr_warn("Receive a invalid heartbeat from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}
#endif
	if (receiver->ptcp_proxy == NULL) {
		pr_debug("Fail to find ptcp proxy: " GUID_PREFIX_FMT,
			GUID_PREFIX_PARTS(receiver->rtps_hdr.ptcp_guid_prefix.id));
		return true;
	}

	if (!ptcp_proxy_authtoken_bypass(&submsg_hb.writer_id, &submsg_hb.reader_id) &&
	    !ptcp_proxy_authtoken_verify(receiver->ptcp_proxy, receiver->info_authtoken)) {
		/* FIXME */
		pr_debug("heartbeat submessage verify authtoken fail");
		return false;
	}

	if (ptcp_dpde_on_heartbeat(receiver, &submsg_hb)) {
		return true;
	}

	if (rtps_entity_id_equal(&submsg_hb.reader_id, &ENTITYID_UNKNOWN)) {
		r = ptcp_get_reader_with_wproxy(receiver->ptcp,
						receiver->ptcp_proxy,
						submsg_hb.writer_id);
	} else {
		r = ptcp_get_reader_with_eid(receiver->ptcp, submsg_hb.reader_id);
	}

	if (r == NULL) {
		pr_debug("Couldn't find a reader with id: " ENTITY_ID_FMT,
				ENTITY_ID_PARTS(submsg_hb.reader_id));
		return false;
	}

	receiver->ptcp->recv_user_hb_cnt++;

	ret = reader_on_new_heartbeat(r, &submsg_hb, receiver->ptcp_proxy);
	if (!ret) {
		pr_debug("reader on new heartbeat fail!:%s\n", reader_get_topicname(r));
	}

	pr_verb("reader on new heartbeat success!:%s\n", reader_get_topicname(r));

	return true;
}

static bool msg_recv_process_submsg_acknack(struct message_processing_info *pmsg_info,
					    const struct submessage_header *psubmsg_hdr,
					    const struct message_receiver *receiver)
{
	struct submessage_acknack	submsg_acknack;
	mvbs_writer_t			*w;

#ifndef MVBS_DES_TURBO
	(void)psubmsg_hdr;
	if (!msg_des_submsg_acknack(pmsg_info, &submsg_acknack)) {
		pr_warn("Receive a invalid acknack from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}
#else
	if (!msg_des_submsg_acknack_payload(pmsg_info, psubmsg_hdr,
					    &submsg_acknack)) {
		pr_warn("Receive a invalid acknack from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));

		return false;
	}
#endif
	if (receiver->ptcp_proxy == NULL) {
		pr_debug("Fail to find ptcp proxy: " GUID_PREFIX_FMT,
			GUID_PREFIX_PARTS(receiver->rtps_hdr.ptcp_guid_prefix.id));
		return true;
	}

	if (!ptcp_proxy_authtoken_bypass(&submsg_acknack.writer_id, &submsg_acknack.reader_id) &&
	    !ptcp_proxy_authtoken_verify(receiver->ptcp_proxy, receiver->info_authtoken)) {
		/* FIXME */
		pr_debug("acknack submessage verify authtoken fail");
		return false;
	}

	if (ptcp_dpde_on_acknack(receiver, &submsg_acknack)) {
		return true;
	}

	w = ptcp_get_writer_with_eid(receiver->ptcp, submsg_acknack.writer_id);
	if (w == NULL) {
		pr_debug("Couldn't find a writer with id: " ENTITY_ID_FMT,
				ENTITY_ID_PARTS(submsg_acknack.writer_id));
		return false;
	}

	receiver->ptcp->recv_user_ack_cnt++;

	writer_on_new_acknack(w, &submsg_acknack, receiver->ptcp_proxy);

	return true;
}

static bool msg_recv_process_submsg_gap(struct message_processing_info *pmsg_info,
					const struct submessage_header *psubmsg_hdr,
					const struct message_receiver *receiver)
{
	struct submessage_gap		submsg_gap;
	mvbs_reader_t			*r;
	bool				ret;

#ifndef MVBS_DES_TURBO
	(void)psubmsg_hdr;
	if (!msg_des_submsg_gap(pmsg_info, &submsg_gap)) {
		pr_warn("Receive a invalid gap from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}
#else
	if (!msg_des_submsg_gap_payload(pmsg_info, psubmsg_hdr, &submsg_gap)) {
		pr_warn("Receive a invalid gap from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}
#endif
	if (receiver->ptcp_proxy == NULL) {
		pr_debug("Fail to find ptcp proxy: " GUID_PREFIX_FMT,
			GUID_PREFIX_PARTS(receiver->rtps_hdr.ptcp_guid_prefix.id));
		return true;
	}

	if (!ptcp_proxy_authtoken_bypass(&submsg_gap.writer_id, &submsg_gap.reader_id) &&
	    !ptcp_proxy_authtoken_verify(receiver->ptcp_proxy, receiver->info_authtoken)) {
		/* FIXME */
		pr_debug("gap submessage verify authtoken fail");
		return false;
	}

	if (ptcp_dpde_on_gap(receiver, &submsg_gap)) {
		return true;
	}

	if (rtps_entity_id_equal(&submsg_gap.reader_id, &ENTITYID_UNKNOWN)) {
		r = ptcp_get_reader_with_wproxy(receiver->ptcp,
						receiver->ptcp_proxy,
						submsg_gap.writer_id);
	} else {
		r = ptcp_get_reader_with_eid(receiver->ptcp, submsg_gap.reader_id);
	}

	if (r == NULL) {
		pr_debug("Couldn't find a reader with id: " ENTITY_ID_FMT,
				ENTITY_ID_PARTS(submsg_gap.reader_id));
		return false;
	}

	receiver->ptcp->recv_user_gap_cnt++;

	ret = reader_on_new_gap(r, &submsg_gap, receiver->ptcp_proxy);
	if (!ret) {
		pr_debug("reader on new gap fail!:%s\n", reader_get_topicname(r));
	}

	return true;
}

static bool msg_recv_process_submsg_e2e(struct message_processing_info *pmsg_info,
					struct message_receiver *receiver)
{
	struct submessage_e2e	submsg_e2e;
	mvbs_reader_t		*r = NULL;

	(void)r;

#ifndef MVBS_DES_TURBO
	if (!msg_des_submsg_e2e(pmsg_info, &submsg_e2e)) {
		pr_warn("Receive a invalid e2e submessage from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}
#else
	if (!msg_des_submsg_e2e_payload(pmsg_info, &submsg_e2e)) {
		pr_warn("Receive a invalid e2e submessage from %s",
				ptcp_proxy_get_name(receiver->ptcp_proxy));
		return false;
	}
#endif

#if 0
	/* FIXME: Maybe this reader object is not usefully for e2e? */

	if (rtps_entity_id_equal(&submsg_e2e.reader_id, &ENTITYID_UNKNOWN)) {
		r = ptcp_get_reader_with_wproxy(receiver->ptcp,
						receiver->ptcp_proxy,
						submsg_e2e.writer_id);
	} else {
		r = ptcp_get_reader_with_eid(receiver->ptcp, submsg_e2e.reader_id);
	}

	if (r == NULL) {
		pr_err(ERR_NOENT, "Fail to find the reader for E2E!\n");

		return false;
	}
#endif

	if (!reader_on_new_e2e(submsg_e2e, &receiver->info_e2e)) {
		pr_warn("Fail to parse e2e submessage!\n");
		return false;
	}

	receiver->info_e2e.enable = true;

	return true;
}

static bool msg_recv_process_submsg(struct message_processing_info *pmsg_info,
				const struct submessage_header *psubmsg_hdr,
				struct message_receiver *receiver,
				struct reader_recorder_request *record_req)
{
	bool process_success = false;

	switch (psubmsg_hdr->id) {
	case RTPS_ACKNACK:
		pr_verb("Processing AckNack submessage\n");
		process_success = msg_recv_process_submsg_acknack(pmsg_info, psubmsg_hdr, receiver);
		break;
	case RTPS_DATA:
		pr_verb("Processing Data submessage\n");
		process_success = msg_recv_process_submsg_data(pmsg_info, psubmsg_hdr, receiver, record_req);
		break;
	case RTPS_HEARTBEAT:
		pr_verb("Processing Heartbeat submessage\n");
		process_success = msg_recv_process_submsg_heartbeat(pmsg_info, receiver);
		break;
	case RTPS_INFO_DST:
		pr_verb("Info_DST submessage not relevant.\n");
		process_success = true; /* Not relevant */
		break;
	case RTPS_INFO_TS:
		pr_verb("Processing INFO_TS submessage.\n");
		process_success = msg_recv_process_submsg_time(pmsg_info, psubmsg_hdr, receiver);
		break;
	case RTPS_INFO_AUTHTOKEN:
		pr_verb("Processing INFO_AUTHTOKEN submessage\n");
		process_success = msg_recv_process_submsg_authtoken(pmsg_info, receiver);
		break;
	case RTPS_GAP:
		pr_verb("Processing GAP submessage\n");
		process_success = msg_recv_process_submsg_gap(pmsg_info, psubmsg_hdr, receiver);
		break;
	case RTPS_INFO_E2E:
		pr_verb("Processing INFO_E2E submessage\n");
		process_success = msg_recv_process_submsg_e2e(pmsg_info, receiver);
		break;
	default:
		pr_verb("Submessage of type %u currently not supported. Skipping..\n",
			(uint8_t)(psubmsg_hdr->id));
		process_success = false;
		break;
	}

	pmsg_info->next_pos += psubmsg_hdr->length +
			       rtps_submsg_header_size();

	return process_success;
}

bool msg_recv_process(struct participant *ptcp, const uint8_t *data,
						uint16_t size, bool discard_own)
{
	struct message_receiver		recv;
	struct rtps_guid_prefix		*guid_prefix;
	struct submessage_header	*submsg_hdr;
	struct submessage_header	*submsg_hdr_next;
	struct submessage_header	*end;
	struct reader_recorder_request 	req;
	struct message_processing_info	msg_info = {
		.data = data,
		.size = size,
		.next_pos = 0,
	};
	uint32_t	offset	= 0;
	bool		ret	= false;

	mvbs_memzero(&recv, sizeof(recv));
	mvbs_memzero(&req, sizeof(req));

	recv.ptcp = ptcp;

	if (!msg_recv_process_header(&msg_info, &recv)) {
		return false;
	}

	if (discard_own) {
		if (rtps_guid_prefix_equal(&recv.rtps_hdr.ptcp_guid_prefix,
					   &recv.ptcp->guid_prefix)) {
			pr_verb("[MessageReceiver]: Received own message.\n");
			return false; /* Don't process our own packet */
		}
	}

	guid_prefix = &recv.rtps_hdr.ptcp_guid_prefix;

	recv.ptcp_proxy = ptcp_get_proxy_with_guid_prefix(ptcp, guid_prefix);

	if (recv.ptcp_proxy != NULL) {
		pr_debug("Get a message from %s", ptcp_proxy_get_name(recv.ptcp_proxy));
	} else {
		pr_debug("A new remote ptcp: " GUID_PREFIX_FMT,
					GUID_PREFIX_PARTS(guid_prefix->id));
	}

	offset = sizeof(recv.rtps_hdr);
	submsg_hdr = (struct submessage_header *)(data + offset);

	end = (struct submessage_header *)(data + size);

	/* The parsing should be stop when submsg_hdr >= end */
	while (submsg_hdr < end) {
		/* Checking if this submsg out of bound of the UDP frame */
		submsg_hdr_next = msg_get_next_submsg(submsg_hdr);
		if (submsg_hdr_next > end) {
			return false;
		}

		ret = msg_recv_process_submsg(&msg_info, submsg_hdr, &recv, &req);
		if (ret == false) {
			// break; /* TODO, FIXME, currently do not drop this packet */
		}

		submsg_hdr = submsg_hdr_next;
	}

	if (req.r != NULL) {
		void reader_record_hook(mvbs_reader_t *r,
				struct participant_proxy *ptcp_proxy,
				struct message_processing_info *pmsg_info,
				uint8_t *data_addr, uint16_t data_size);

		reader_record_hook(req.r, req.ptcp_proxy, req.pmsg_info,
				   req.data_addr, req.data_size);
	}

	return true;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
