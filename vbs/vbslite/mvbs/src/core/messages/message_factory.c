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

#define MVBSLOG_MODULE MVBSLOG_MODULE_MSG_OUT

#include <core/core.h>
#include <mvbs/rtps/message.h>
#include <messages/message_factory.h>
#include <mcdr/mcdr.h>
#include <qos/e2e.h>
#include <security/security.h>
#include <diag/diag.h>

/* The first bytes incl. submessagelength don't count */
static const uint8_t num_bytes_until_end_of_len = 4;

static inline uint16_t bitmap_size_align_up(uint32_t numbits)
{
	return (uint16_t)(4U * ((numbits + 31U) / 32U));
}

#ifndef MVBS_SER_TURBO
static bool rtps_msg_ser_header(struct mvbs_cdr *buffer,
				struct message_header *header)
{
	bool ret = true;

	ret = mcdr_serialize_array_uint8_t(buffer, header->protocol_name,
					   sizeof(header->protocol_name));
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize (protocol_name) in RTPS header.");
		return ret;
	}

	ret = mcdr_serialize_array_uint8_t(
		buffer, (const uint8_t *)(&(header->protocol_version)),
		sizeof(struct rtps_version));
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize (protocol_version) in RTPS header.");
		return ret;
	}

	ret = mcdr_serialize_array_uint8_t(buffer, header->vendor_id.id,
					   sizeof(struct rtps_vendor_id));
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize (vendor_id) in RTPS header.");
		return ret;
	}

	ret = mcdr_serialize_array_uint8_t(buffer, header->ptcp_guid_prefix.id,
					   sizeof(struct rtps_guid_prefix));
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize (guid_prefix) in RTPS header.");
		return ret;
	}

	return ret;
}
#endif

bool rtps_msg_add_header(struct mvbs_cdr *payload,
			 const struct rtps_guid_prefix *pprefix)
{
#ifdef MVBS_SER_TURBO
	struct message_header header = {
		.protocol_name = { 'R', 'T', 'P', 'S' },
		.protocol_version = PROTOCOLVERSION,
		.vendor_id = VENDOR_ID,
		.ptcp_guid_prefix = *pprefix,
	};

	if (!mcdr_check_buffer(payload, sizeof(header))) {
		return false;
	}

	mvbs_memcpy(payload->cur_pos, &header, sizeof(header));
	payload->cur_pos += sizeof(header);
	payload->last_data_size = sizeof(uint8_t);
#else
	struct message_header header;
	const char *str = "RTPS";

	mvbs_memcpy(header.protocol_name, str, 4);
	header.protocol_version = PROTOCOLVERSION;
	header.vendor_id = VENDOR_ID;
	header.ptcp_guid_prefix = *pprefix;

	if (!rtps_msg_ser_header(payload, &header)) {
		pr_warn("Message serialize RTPS header fail.\n");
		return false;
	}
#endif
	return true;
}

static inline bool rtps_msg_ser_submsg_header(struct mvbs_cdr *cdr,
					      uint8_t submsg_id, uint8_t flags,
					      uint16_t octets_to_next_header)
{
#ifdef MVBS_SER_TURBO
	struct submessage_header header = {
		.id = submsg_id,
		.flags = flags,
		.length = octets_to_next_header,
	};

	if (!mcdr_check_buffer(cdr, sizeof(header))) {
		return false;
	}

	mvbs_memcpy(cdr->cur_pos, &header, sizeof(header));
	cdr->cur_pos += sizeof(header);
	cdr->last_data_size = sizeof(uint16_t);
#else
	if (!mcdr_serialize_uint8_t(cdr, submsg_id)) {
		pr_err(ERR_MCDR, "Fail to serialize (submsg_id) in submsg header.");
		return false;
	}

	if (!mcdr_serialize_uint8_t(cdr, flags)) {
		pr_err(ERR_MCDR, "Fail to serialize (flags) in submsg header.");
		return false;
	}

	if (!mcdr_serialize_uint16_t(cdr, octets_to_next_header)) {
		pr_err(ERR_MCDR, "Fail to serialize (octets_to_next_header) in submsg header.");
		return false;
	}
#endif
	return true;
}

static inline bool rtps_msg_ser_entity_id(struct mvbs_cdr *cdr,
					  const struct rtps_entity_id *id)
{
	const struct rtps_entity_id *eid = (id == NULL) ? &ENTITYID_UNKNOWN : id;

#ifdef MVBS_SER_TURBO
	if (!mcdr_check_buffer(cdr, sizeof(*eid))) {
		pr_err(ERR_MCDR, "Fail to serialize entity id in submsg");
		return false;
	}

	mvbs_memcpy(cdr->cur_pos, eid, sizeof(*eid));
	cdr->cur_pos += sizeof(*eid);
	cdr->last_data_size = sizeof(uint8_t);
#else
	if (!mcdr_serialize_array_uint8_t(cdr, eid->entity_key,
					  sizeof(eid->entity_key))) {
		pr_err(ERR_MCDR, "Fail to serialize eid->entity_key.");
		return false;
	}

	if (!mcdr_serialize_uint8_t(cdr, eid->entity_kind)) {
		pr_err(ERR_MCDR, "Fail to serialize eid->entity_kind.");
		return false;
	}
#endif

	return true;
}

static inline bool rtps_msg_ser_sn(struct mvbs_cdr *cdr,
				   const struct rtps_sn *sn)
{
#ifdef MVBS_SER_TURBO
	if (!mcdr_check_buffer(cdr, sizeof(*sn))) {
		pr_err(ERR_MCDR, "Fail to serialize rtps sn in submsg");
		return false;
	}

	mvbs_memcpy(cdr->cur_pos, sn, sizeof(*sn));
	cdr->cur_pos += sizeof(*sn);
	cdr->last_data_size = sizeof(uint32_t);
#else
	if (!mcdr_serialize_uint32_t(cdr, (uint32_t)sn->high)) {
		pr_err(ERR_MCDR, "Fail to serialize sn->high.");
		return false;
	}

	if (!mcdr_serialize_uint32_t(cdr, sn->low)) {
		pr_err(ERR_MCDR, "Fail to serialize sn->low.");
		return false;
	}
#endif

	return true;
}

static inline bool rtps_msg_ser_sn_set(struct mvbs_cdr *cdr,
				       const struct rtps_sn_set *sn_set)
{
#ifdef MVBS_DES_TURBO
	uint32_t bitmap_size = bitmap_size_align_up(sn_set->num_bits);
	uint32_t unused = SNS_NITEMS * sizeof(uint32_t) - bitmap_size;
	uint32_t real_size = sizeof(*sn_set) - unused;

	if(!mcdr_check_buffer(cdr, real_size)){
		return false;
	}

	mvbs_memcpy(cdr->cur_pos, sn_set, real_size);
	cdr->cur_pos += real_size;
	cdr->last_data_size = sizeof(uint32_t);
#else
	if (!rtps_msg_ser_sn(cdr, &sn_set->base)) {
		pr_err(ERR_MCDR, "Fail to serialize sn_set->base.");
		return false;
	}

	if (!mcdr_serialize_uint32_t(cdr, sn_set->num_bits)) {
		pr_err(ERR_MCDR, "Fail to serialize sn_set->num_bits.");
		return false;
	}

	if (sn_set->num_bits != 0U) {
		uint16_t bitmap_size = bitmap_size_align_up(sn_set->num_bits);

		if (!mcdr_serialize_array_uint8_t(cdr,
					(const uint8_t *)(sn_set->bitmap),
					bitmap_size)) {
			pr_err(ERR_MCDR, "Fail to serialize sn_set->bitmap.");
			return false;
		}
	}
#endif
	return true;
}

bool rtps_msg_ser_timestamp(struct mvbs_cdr *cdr,
			    const struct mvbs_time *rtps_timestamp)
{
#ifdef MVBS_SER_TURBO
	if (!mcdr_check_buffer(cdr, sizeof(*rtps_timestamp))) {
		pr_err(ERR_MCDR, "Fail to serialize rtps timestamp in submsg");
		return false;
	}

	mvbs_memcpy(cdr->cur_pos, rtps_timestamp, sizeof(*rtps_timestamp));
	cdr->cur_pos += sizeof(*rtps_timestamp);
	cdr->last_data_size = sizeof(uint32_t);

#else
	if (!mcdr_serialize_int32_t(cdr, rtps_timestamp->seconds)) {
		pr_err(ERR_MCDR, "Fail to serialize timestamp->seconds.");
		return false;
	}

	/*
	 * TBD
	 * The time format for external output is {seconds, fractions}
	 * Need to convert nanoseconds into fractions
	 */
	if (!mcdr_serialize_uint32_t(cdr, rtps_timestamp->nanosec)) {
		pr_err(ERR_MCDR, "Fail to serialize timestamp->nanosec.");
		return false;
	}
#endif
	return true;
}

static inline bool rtps_msg_ser_authtoken(struct mvbs_cdr *cdr, uint32_t authtoken)
{
	if (!mcdr_serialize_uint32_t(cdr, authtoken)) {
		pr_err(ERR_MCDR, "Fail to serialize authtoken.");
		return false;
	}

	return true;
}

bool rtps_msg_add_submsg_gap(struct mvbs_cdr *cdr,
			     const struct rtps_entity_id *writer_id,
			     const struct rtps_entity_id *reader_id,
			     struct rtps_sn gap_start,
			     struct rtps_sn_set *gap_list)
{
	uint16_t 		octets_to_next_header;

	octets_to_next_header = msg_get_submsg_gap_raw_size(*gap_list) -
				num_bytes_until_end_of_len;

#ifdef MVBS_SER_TURBO
	struct submessage_gap	gap = { 0 };
	uint16_t bitmap_size = bitmap_size_align_up(gap_list->num_bits);
	uint16_t unused = SNS_NITEMS * sizeof(uint32_t) - bitmap_size;

	if (!mcdr_check_buffer(cdr, (sizeof(gap) - unused))) {
		pr_err(ERR_MCDR, "Fail to serialize gap submsg");
		return false;
	}

	gap.header.id = RTPS_GAP;
	gap.header.flags = FLAG_MVBS_ENDIANESS;
	gap.header.length = octets_to_next_header;
	gap.reader_id = *reader_id;
	gap.writer_id = *writer_id;
	gap.gap_start = gap_start;
	gap.gap_list = *gap_list;

	mvbs_memcpy(cdr->cur_pos, &gap, (sizeof(gap) - unused));
	cdr->cur_pos += (sizeof(gap) - unused);
	cdr->last_data_size = sizeof(uint8_t);
#else

	bool ret = rtps_msg_ser_submsg_header(cdr, RTPS_GAP, FLAG_MVBS_ENDIANESS,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize GAP (submsg_header).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, reader_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize GAP (reader_id).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, writer_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize GAP (writer_id).");
		return false;
	}

	ret = rtps_msg_ser_sn(cdr, &gap_start);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize GAP (gap_start).");
		return false;
	}

	ret = rtps_msg_ser_sn_set(cdr, gap_list);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize GAP (gap_list).");
		return false;
	}
#endif
	return true;
}

bool rtps_msg_add_submsg_acknack(struct mvbs_cdr *cdr,
				 const struct rtps_entity_id *writer_id,
				 const struct rtps_entity_id *reader_id,
				 const struct rtps_sn_set *sn_state,
				 int32_t acknack_count, bool final_flag)
{
	bool		ret;
	uint8_t		flags = FLAG_MVBS_ENDIANESS;
	uint16_t	octets_to_next_header;

	octets_to_next_header = msg_get_submsg_acknack_raw_size(*sn_state) -
				num_bytes_until_end_of_len;

	if (final_flag) {
		flags |= FLAG_FINAL;
	}

#ifdef MVBS_DES_TURBO
	struct submessage_acknack acknack = { 0 };

	if (!mcdr_check_buffer(cdr, (sizeof(acknack) - 16U))) {
		return false;
	}

	acknack.header.id = RTPS_ACKNACK;
	acknack.header.flags = flags;
	acknack.header.length = octets_to_next_header;

	acknack.reader_id = *reader_id;
	acknack.writer_id = *writer_id;
	mvbs_memcpy(cdr->cur_pos, &acknack, sizeof(acknack) - sizeof(struct rtps_sn_set) - 4);
	cdr->cur_pos += sizeof(acknack) - sizeof(struct rtps_sn_set) - 4;
	cdr->last_data_size = sizeof(uint32_t);
#else
	ret = rtps_msg_ser_submsg_header(cdr, RTPS_ACKNACK, flags,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize ACKNACK (submsg_header).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, reader_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize ACKNACK (reader_id).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, writer_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize ACKNACK (writer_id).");
		return false;
	}

#endif
	ret = rtps_msg_ser_sn_set(cdr, sn_state);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize ACKNACK (gap_list).");
		return false;
	}

	if (!mcdr_serialize_uint32_t(cdr, (uint32_t)acknack_count)) {
		pr_err(ERR_MCDR, "Fail to serialize ACKNACK (count).");
		return false;
	}

	return true;
}

bool rtps_msg_add_submsg_heartbeat(struct mvbs_cdr *cdr,
				   const struct rtps_entity_id *reader_id,
				   const struct rtps_entity_id *writer_id,
				   struct rtps_sn first_sn,
				   struct rtps_sn last_sn,
				   uint32_t hb_count,
				   bool final, bool liveliness)
{
	uint8_t		flags = FLAG_MVBS_ENDIANESS;
	uint16_t	octets_to_next_header;

	octets_to_next_header = rpts_submsg_heartbeat_size() -
				num_bytes_until_end_of_len;

	if (final) {
		flags |= FLAG_FINAL;
	}

	if (liveliness) {
		flags |= FLAG_HB_LIVELINESS;
	}

#ifdef MVBS_SER_TURBO
	struct submessage_heartbeat hb = { 0 };

	if (!mcdr_check_buffer(cdr, (sizeof(hb)))) {
		return false;
	}

	hb.header.id = RTPS_HEARTBEAT;
	hb.header.flags = flags;
	hb.header.length = octets_to_next_header;

	hb.reader_id = *reader_id;
	hb.writer_id = *writer_id;
	hb.first_sn = first_sn;
	hb.last_sn = last_sn;
	hb.count = hb_count;

	mvbs_memcpy(cdr->cur_pos, &hb, sizeof(hb));
	cdr->cur_pos += sizeof(hb);
	cdr->last_data_size = sizeof(uint32_t);
#else
	bool ret = rtps_msg_ser_submsg_header(cdr, RTPS_HEARTBEAT, flags,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize HEARTBEAT (submsg_header).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, reader_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize HEARTBEAT (reader_id).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, writer_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize HEARTBEAT (writer_id).");
		return false;
	}

	ret = rtps_msg_ser_sn(cdr, &first_sn);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize HEARTBEAT (first_sn).");
		return false;
	}

	ret = rtps_msg_ser_sn(cdr, &last_sn);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize HEARTBEAT (last_sn).");
		return false;
	}

	if (!mcdr_serialize_uint32_t(cdr, hb_count)) {
		pr_err(ERR_MCDR, "Fail to serialize HEARTBEAT (count).");
		return false;
	}
#endif
	return true;
}

bool rtps_msg_add_submsg_timestamp(struct mvbs_cdr *cdr,
				   const struct mvbs_time *ts)
{
#ifdef MVBS_SER_TURBO
	struct submessage_time ts_submsg = { 0 };

	if (!mcdr_check_buffer(cdr, (sizeof(ts_submsg)))) {
		return false;
	}

	ts_submsg.header.id = RTPS_INFO_TS;
	ts_submsg.header.flags = FLAG_MVBS_ENDIANESS;
	ts_submsg.header.length = sizeof(ts_submsg.rtps_timestamp);
	ts_submsg.rtps_timestamp = *ts;

	mvbs_memcpy(cdr->cur_pos, &ts_submsg, sizeof(ts_submsg));
	cdr->cur_pos += sizeof(ts_submsg);
	cdr->last_data_size = sizeof(uint32_t);
#else
	bool		ret;
	uint16_t	octets_to_next_header;

	if (mcdr_buffer_remaining(cdr) < rtps_submsg_info_time_size()) {
		return false;
	}

	octets_to_next_header = (uint16_t)sizeof(struct mvbs_time);

	ret = rtps_msg_ser_submsg_header(cdr, RTPS_INFO_TS, FLAG_MVBS_ENDIANESS,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_TS (submsg_header).");
		return false;
	}

	ret = rtps_msg_ser_timestamp(cdr, ts);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_TS (timestamp).");
		return false;
	}
#endif
	return true;
}

bool rtps_msg_add_info_authtoken(struct mvbs_cdr *cdr, const struct participant *ptcp,
					const struct participant_proxy *ptcp_proxy)
{
	uint16_t octets_to_next_header	= 0;
	uint32_t authtoken		= 0;

	if (!ptcp_security_is_enabled(ptcp)) {
		return true;
	}

	if (!ptcp_proxy_authtoken_is_ready(ptcp_proxy)) {
		return true;
	}

	if (mcdr_buffer_remaining(cdr) < rtps_submsg_info_time_size()) {
		return false;
	}

#ifdef MVBS_DES_TURBO
	struct submessage_authtoken auth = { 0 };

	if (!mcdr_check_buffer(cdr, sizeof(auth))) {
		return false;
	}

	authtoken = ptcp_proxy_authtoken_get(ptcp_proxy);
	octets_to_next_header = (uint16_t)sizeof(authtoken);

	auth.header.id = RTPS_INFO_AUTHTOKEN;
	auth.header.flags = FLAG_MVBS_ENDIANESS;
	auth.header.length = octets_to_next_header;
	auth.authtoken = authtoken;

	mvbs_memcpy(cdr->cur_pos, &auth, sizeof(auth));
	cdr->cur_pos += sizeof(auth);
	cdr->last_data_size = sizeof(uint32_t);
#else
	bool ret			= false;

	authtoken = ptcp_proxy_authtoken_get(ptcp_proxy);

	octets_to_next_header = (uint16_t)sizeof(authtoken);

	ret = rtps_msg_ser_submsg_header(cdr, RTPS_INFO_AUTHTOKEN,
					 FLAG_MVBS_ENDIANESS,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_AUTHTOKEN (submsg_header).");
		return false;
	}

	ret = rtps_msg_ser_authtoken(cdr, authtoken);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_AUTHTOKEN (authtoken).");
		return false;
	}
#endif
	return true;
}

bool rtps_msg_init_info_authtoken(struct mvbs_cdr *cdr, uint32_t *token_start_pos,
					const struct participant *ptcp)
{
	uint32_t authtoken		= 0; /* init authtoken is zero */
	uint16_t octets_to_next_header	= 0;

	if (!ptcp_security_is_enabled(ptcp)) {
		return true;
	}

	*token_start_pos = mcdr_buffer_length(cdr);

	if (mcdr_buffer_remaining(cdr) < rtps_submsg_info_time_size()) {
		return false;
	}

	octets_to_next_header = (uint16_t)sizeof(authtoken);

#ifdef MVBS_DES_TURBO
	struct submessage_authtoken auth = {
		.header.id = RTPS_INFO_AUTHTOKEN,
		.header.flags = FLAG_MVBS_ENDIANESS,
		.header.length = octets_to_next_header,
		.authtoken = authtoken,
	};

	if(!mcdr_check_buffer(cdr, sizeof(auth))) {
		return false;
	}

	mvbs_memcpy(cdr->cur_pos, &auth, sizeof(auth));
	cdr->cur_pos += sizeof(auth);
	cdr->last_data_size = sizeof(uint32_t);
#else

	bool ret = rtps_msg_ser_submsg_header(cdr, RTPS_INFO_AUTHTOKEN,
					 FLAG_MVBS_ENDIANESS,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_AUTHTOKEN (submsg_header).");
		return false;
	}

	/* Just takes up buffer space */
	ret = rtps_msg_ser_authtoken(cdr, authtoken);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_AUTHTOKEN (authtoken).");
		return false;
	}
#endif
	return true;
}

bool rtps_msg_update_info_authtoken(struct mvbs_cdr *cdr, uint32_t token_start_pos,
					const struct participant *ptcp,
					const struct participant_proxy *ptcp_proxy)
{
	bool ret		= false;
	uint32_t authtoken	= 0;

	if (!ptcp_security_is_enabled(ptcp)) {
		return true;
	}

	if (mcdr_buffer_has_error(cdr)) {
		return false;
	}

	mcdr_reset_buffer_offset(cdr, token_start_pos + 4);

	authtoken = ptcp_proxy_authtoken_get(ptcp_proxy);

	ret = rtps_msg_ser_authtoken(cdr, authtoken);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_AUTHTOKEN (authtoken).");
		return false;
	}

	return true;
}

bool rtps_msg_add_submsg_e2e(struct mvbs_cdr *cdr,
				  const struct serialized_payload *payload,
				  const struct rtps_entity_id *reader_id,
				  const struct rtps_entity_id *writer_id,
				  struct rtps_sn *sn)
{
#ifdef MVBS_DES_TURBO
	struct submessage_e2e e2e = { 0 };

	e2e.header.id = RTPS_INFO_E2E;
	e2e.header.flags = FLAG_MVBS_ENDIANESS;
	e2e.header.length = 8U;

	e2e.length = payload->recv_size;

	uint32_t crc = e2e_calculate_crc32P4(payload->data, payload->recv_size,
						reader_id, writer_id, sn);

	e2e.crc = crc;

	mvbs_memcpy(cdr->cur_pos, &e2e, sizeof(e2e));
	cdr->cur_pos += sizeof(e2e);
	cdr->last_data_size = 4U;
#else
	bool		ret;
	uint32_t	crc;

	ret = rtps_msg_ser_submsg_header(cdr, RTPS_INFO_E2E, FLAG_MVBS_ENDIANESS, 8);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_E2E (submsg_header).");
		return false;
	}

	if (!mcdr_serialize_uint32_t(cdr, payload->recv_size)) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_E2E (length).");
		return false;
	}

	crc = e2e_calculate_crc32P4(payload->data, payload->recv_size, reader_id, writer_id, sn);

	if (!mcdr_serialize_uint32_t(cdr, crc)) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_E2E (CRC).");
		return false;
	}
#endif
	return true;
}

bool rtps_msg_update_submsg_e2e(struct mvbs_cdr *cdr,
				mvbs_writer_t *w,
				struct rtps_entity_id *reader_id,
				struct writer_cache_change *wcc)
{
	uint32_t		crc = 0U;
	uint8_t			*data_ptr = writer_cache_get_cc_payload(wcc);

	struct rtps_entity_id	writer_id =  { { 0 }, 0 };

	writer_id = writer_get_eid(w);

	if (mcdr_buffer_has_error(cdr)) {
		return false;
	}

	crc = e2e_calculate_crc32P4(data_ptr, wcc->real_size, reader_id, &writer_id, &wcc->cc.sn);

	/* 4. replace crc */
	if (!mcdr_serialize_uint32_t(cdr, crc)) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_E2E (CRC).");
		return false;
	}

	return true;
}

bool rtps_msg_init_submsg_e2e(struct mvbs_cdr *cdr,
			    const struct writer_cache_change *wcc)
{
#ifdef MVBS_DES_TURBO
	if (!mcdr_check_buffer(cdr, sizeof(struct submessage_e2e))) {
		return false;
	}

	struct submessage_e2e e2e = {
		.header.id = RTPS_INFO_E2E,
		.header.flags = FLAG_MVBS_ENDIANESS,
		.header.length = 8U,
		.length = wcc->real_size,
		.crc = 0U,
	};

	mvbs_memcpy(cdr->cur_pos, &e2e, sizeof(e2e));
	cdr->cur_pos += sizeof(e2e);
	cdr->last_data_size = 4U;

#else
	bool				ret = false;
	uint32_t			crc = 0U;

	ret = rtps_msg_ser_submsg_header(cdr, RTPS_INFO_E2E,
					 FLAG_MVBS_ENDIANESS, 8);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_E2E (submsg_header).");
		return false;
	}

	if (!mcdr_serialize_uint32_t(cdr, wcc->real_size)) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_E2E (length).");
		return false;
	}

	/* Just takes up buffer space */
	if (!mcdr_serialize_uint32_t(cdr, crc)) {
		pr_err(ERR_MCDR, "Fail to serialize INFO_E2E (CRC).");
		return false;
	}
#endif
	return true;
}

bool rtps_msg_add_submsg_data_raw(struct mvbs_cdr *cdr, const struct rtps_sn *sn,
				  const uint8_t *data, uint16_t length,
				  bool contains_inline_qos,
				  const struct rtps_entity_id *writer_id,
				  const struct rtps_entity_id *reader_id)
{
	bool	ret;
	uint8_t	flags = FLAG_MVBS_ENDIANESS;
	uint16_t extra_flags = 0;
	uint16_t octets_to_inlineqos;
	uint16_t octets_to_next_header;

	octets_to_next_header = rtps_submsg_data_hdr_size() +
				length - num_bytes_until_end_of_len;

	if (contains_inline_qos) {
		flags |= FLAG_INLINE_QOS;
	}

	if (length > 0U) {
		flags |= FLAG_DATA_PAYLOAD;
	}

	ret = rtps_msg_ser_submsg_header(cdr, RTPS_DATA, flags,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (submsg_header).");
		return false;
	}

	if (!mcdr_serialize_uint16_t(cdr, extra_flags)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (extra_flags).");
		return false;
	}

	octets_to_inlineqos = 4 + 4 + 8; /* EntityIds + SequenceNumber*/
	if (!mcdr_serialize_uint16_t(cdr, octets_to_inlineqos)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (octets_to_inlineqos).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, reader_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (reader_id).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, writer_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (writer_id).");
		return false;
	}

	ret = rtps_msg_ser_sn(cdr, sn);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (sequence_number).");
		return false;
	}

	if (!mcdr_serialize_array_uint8_t(cdr, data, length)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (data).");
		return false;
	}

	return true;
}

bool rtps_msg_add_submsg_data_wrap(struct mvbs_cdr *cdr, uint16_t extra_flags,
				   const struct rtps_sn *sn,
				   const struct rtps_entity_id *writer_id,
				   const struct rtps_entity_id *reader_id,
				   bool (*fn)(struct mvbs_cdr *cdr, void *arg),
				   void *arg)
{
	bool		ret;
	uint8_t		flags = FLAG_MVBS_ENDIANESS;
	uint16_t	octets_to_inlineqos;
	uint16_t	octets_to_next_header;
	struct mvbs_cdr	cdr_tmp;

	mcdr_copy_buffer(&cdr_tmp, cdr);

	mcdr_serialize_uint32_t(cdr, 0);

	if (!mcdr_serialize_uint16_t(cdr, extra_flags)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (extra_flags).");
		return false;
	}

	octets_to_inlineqos = 4 + 4 + 8; /* EntityIds + SequenceNumber */
	if (!mcdr_serialize_uint16_t(cdr, octets_to_inlineqos)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (octets_to_inlineqos).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, reader_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (reader_id).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, writer_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (writer_id).");
		return false;
	}

	ret = rtps_msg_ser_sn(cdr, sn);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (sequence_number).");
		return false;
	}

	fn(cdr, arg);

	octets_to_next_header = mcdr_buffer_length(cdr) - mcdr_buffer_length(&cdr_tmp) - 4;

	cdr = &cdr_tmp;

	flags |= FLAG_DATA_PAYLOAD;

	ret = rtps_msg_ser_submsg_header(cdr, RTPS_DATA, flags,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (submsg_header).");
		return false;
	}

	return true;
}

bool rtps_msg_add_submsg_data(struct mvbs_cdr *cdr,
			      struct writer_cache_change *wcc,
			      bool contains_inline_qos,
			      const struct rtps_entity_id *writer_id,
			      const struct rtps_entity_id *reader_id)
{
	uint8_t		flags = FLAG_MVBS_ENDIANESS;
	uint16_t	extra_flags = 0;
	uint16_t	octets_to_inlineqos;
	uint16_t	octets_to_next_header;

	octets_to_next_header = rtps_submsg_data_hdr_size() +
				(uint16_t)wcc->real_size -
				num_bytes_until_end_of_len;

	if (contains_inline_qos) {
		flags |= FLAG_INLINE_QOS;
	}

	if (wcc->real_size > 0U) {
		flags |= FLAG_DATA_PAYLOAD;
	}

#ifdef MVBS_SER_TURBO
	struct submessage_data data = { 0 };

	if (!mcdr_check_buffer(cdr, sizeof(data) + wcc->real_size)) {
		return false;
	}

	data.header.id = RTPS_DATA;
	data.header.flags = flags;
	data.header.length = octets_to_next_header;

	data.extra_flags = extra_flags;
	octets_to_inlineqos = 4 + 4 + 8; /* EntityIds + SequenceNumber */
	data.offset_to_inlineqos = octets_to_inlineqos;
	data.reader_id = *reader_id;
	data.writer_id = *writer_id;
	data.writer_sn = wcc->cc.sn;

	mvbs_memcpy(cdr->cur_pos, &data, sizeof(data));
	cdr->cur_pos += sizeof(data);
	cdr->last_data_size = sizeof(uint32_t);

	mvbs_memcpy(cdr->cur_pos, writer_cache_get_cc_payload(wcc), (uint16_t)wcc->real_size);
	cdr->cur_pos += wcc->real_size;
	cdr->last_data_size = sizeof(uint8_t);

#else
	bool ret = rtps_msg_ser_submsg_header(cdr, RTPS_DATA, flags,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (submsg_header).");
		return false;
	}

	if (!mcdr_serialize_uint16_t(cdr, extra_flags)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (extra_flags).");
		return false;
	}

	octets_to_inlineqos = 4 + 4 + 8; /* EntityIds + SequenceNumber */
	if (!mcdr_serialize_uint16_t(cdr, octets_to_inlineqos)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (octets_to_inlineqos).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, reader_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (reader_id).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, writer_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (writer_id).");
		return false;
	}

	ret = rtps_msg_ser_sn(cdr, &wcc->cc.sn);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (sequence_number).");
		return false;
	}

	if (!mcdr_serialize_array_uint8_t(cdr,
				writer_cache_get_cc_payload(wcc),
				(uint16_t)wcc->real_size)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (data).");
		return false;
	}
#endif

	return true;
}

static bool cdr_serialize_data_submessage_header(struct mvbs_cdr *cdr,
						size_t data_length,
						const struct rtps_entity_id *sender,
						const struct rtps_entity_id *receiver,
						struct rtps_sn sn,
						uint16_t extra_flags)
{
	uint16_t	octets_to_inlineqos;
	uint16_t	octets_to_next_header;
	uint8_t		flags = FLAG_MVBS_ENDIANESS;

	octets_to_next_header = rtps_submsg_data_hdr_size() +
				data_length - num_bytes_until_end_of_len;

	flags |= FLAG_DATA_PAYLOAD;

#ifdef MVBS_SER_TURBO
	struct submessage_data data = { 0 };

	if (!mcdr_check_buffer(cdr, sizeof(data))) {
		return false;
	}

	data.header.id = RTPS_DATA;
	data.header.flags = flags;
	data.header.length = octets_to_next_header;

	data.extra_flags = extra_flags;
	octets_to_inlineqos = 4 + 4 + 8; /* EntityIds + SequenceNumber */
	data.offset_to_inlineqos = octets_to_inlineqos;
	data.reader_id = *receiver;
	data.writer_id = *sender;
	data.writer_sn = sn;

	mvbs_memcpy(cdr->cur_pos, &data, sizeof(data));
	cdr->cur_pos += sizeof(data);
	cdr->last_data_size = sizeof(uint32_t);
#else

	bool ret = rtps_msg_ser_submsg_header(cdr, RTPS_DATA, flags,
					 octets_to_next_header);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (submsg_header).");
		return false;
	}

	if (!mcdr_serialize_uint16_t(cdr, extra_flags)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (extra_flags).");
		return false;
	}

	octets_to_inlineqos = 4 + 4 + 8; /* EntityIds + SequenceNumber */
	if (!mcdr_serialize_uint16_t(cdr, octets_to_inlineqos)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (octets_to_inlineqos).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, receiver);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (reader_id).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, sender);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (writer_id).");
		return false;
	}

	ret = rtps_msg_ser_sn(cdr, &sn);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (sequence_number).");
		return false;
	}
#endif
	return true;
}

bool rtps_msg_add_submsg_writer_edp(struct mvbs_cdr *cdr,
				       const struct rtps_entity_id *sender,
				       const struct rtps_entity_id *receiver,
				       struct rtps_sn sn,
				       const struct writer *w)
{
	size_t	len;
	bool	ret;

	if ((cdr == NULL) || (w == NULL)) {
		return false;
	}

	len = cdr_serialize_writer_edp_length(w);

	if (mcdr_buffer_remaining(cdr) < len + rtps_submsg_data_hdr_size()) {
		return false;
	}

	ret = cdr_serialize_data_submessage_header(cdr, len,
						   sender, receiver, sn, 0);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize spdp_pdp (header).");
		return false;
	}

	if (cdr_serialize_writer_edp(cdr, w) != 0) {
		pr_debug("Fail to serialize DATA (data).");
		return false;
	}

	return true;
}

bool rtps_msg_add_submsg_reader_edp(struct mvbs_cdr *cdr,
				       const struct rtps_entity_id *sender,
				       const struct rtps_entity_id *receiver,
				       struct rtps_sn sn,
				       const struct reader *r)
{
	size_t	len;
	bool	ret;

	if ((cdr == NULL) || (r == NULL)) {
		return false;
	}

	len = cdr_serialize_reader_edp_length(r);

	if (mcdr_buffer_remaining(cdr) < len + rtps_submsg_data_hdr_size()) {
		return false;
	}

	ret = cdr_serialize_data_submessage_header(cdr, len,
						   sender, receiver, sn, 0);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize spdp_pdp (header).");
		return false;
	}

	if (cdr_serialize_reader_edp(cdr, r) != 0) {
		pr_debug("Fail to serialize DATA (data).");
		return false;
	}

	return true;
}

bool rtps_msg_add_submsg_data_sedp_edp(struct mvbs_cdr *cdr,
				       const struct rtps_entity_id *sender,
				       const struct rtps_entity_id *receiver,
				       struct rtps_sn sn,
				       const struct participant *ptcp,
				       const struct endpoint_attr *attr,
				       struct rtps_entity_id eid)
{
	size_t	data_length;
	bool	ret;

	if ((cdr == NULL) || (ptcp == NULL) || (attr == NULL)) {
		return false;
	}

	data_length = cdr_serialize_sedp_edp_length(attr);

	if (mcdr_buffer_remaining(cdr) < data_length + rtps_submsg_data_hdr_size()) {
		return false;
	}

	ret = cdr_serialize_data_submessage_header(cdr, data_length,
						   sender, receiver, sn, 0);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize spdp_pdp (header).");
		return false;
	}

	if (cdr_serialize_sedp_edp(cdr, ptcp, attr, eid) != 0) {
		pr_debug("Fail to serialize DATA (data).");
		return false;
	}

	return true;
}

bool rtps_msg_add_submsg_data_sedp_offline_edp(struct mvbs_cdr *cdr,
				       const struct rtps_entity_id *sender,
				       const struct rtps_entity_id *receiver,
				       struct rtps_sn sn,
				       struct rtps_guid_prefix *guid,
				       struct rtps_entity_id  offline_eid)
{
	size_t	data_length;
	bool	ret;

	if ((cdr == NULL) || (guid == NULL)) {
		return false;
	}

	data_length = cdr_serialize_sedp_offline_edp_length();

	ret = cdr_serialize_data_submessage_header(cdr, data_length,
						   sender, receiver, sn, 0);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (submsg_header).");
		return false;
	}

	if (cdr_serialize_sedp_edp_offline(cdr, guid, offline_eid) != 0) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (data).");
	}

	return true;
}

bool rtps_msg_add_submsg_data_spdp_pdp(struct mvbs_cdr *cdr,
				       const struct rtps_entity_id *writer_id,
				       const struct rtps_entity_id *receiver,
				       struct rtps_sn sn,
				       struct participant *ptcp,
				       struct rtps_property *property,
				       int32_t pktnum)
{
	size_t data_length;
	uint16_t extra_flags = 0;

	if ((cdr == NULL) || (ptcp == NULL)) {
		return false;
	}

	data_length = cdr_serialize_spdp_pdp_length(ptcp, property, pktnum);

	if (mcdr_buffer_remaining(cdr) < data_length) {
		return false;
	}

	if(ptcp->is_recorder) {
		extra_flags = EXTRA_FLAGS_RECORDER_DATA;
	}

	if (!cdr_serialize_data_submessage_header(cdr, data_length, writer_id,
						  receiver, sn, extra_flags)) {
		pr_err(ERR_MCDR, "Fail to serialize spdp_pdp (header).");
		return false;
	}

	if (cdr_serialize_spdp_pdp(cdr, ptcp, property, pktnum) != 0) {
		pr_err(ERR_MCDR, "Fail to serialize spdp_pdp (data).");
		return false;
	}

	return true;
}

bool ptcp_send_submsg_data_wrap(struct participant *ptcp,
				locator_t *loc, bool link_bakup,
				struct mvbs_cdr *cdr,
				uint16_t extra_flags,
				struct rtps_sn *sn,
				const struct rtps_entity_id *writer_id,
				const struct rtps_entity_id *reader_id,
				bool (*fn)(struct mvbs_cdr *cdr, void *arg),
				void *arg)
{
	struct mvbs_cdr	cdr_iter;
	uint32_t	octets_to_next_header_offset;
	uint16_t	octets_to_inlineqos;
	uint16_t	octets_to_next_header;
	uint8_t		flags = FLAG_MVBS_ENDIANESS;
	bool		ret;
	bool		repeat;

	if (!mcdr_serialize_uint8_t(cdr, RTPS_DATA)) {
		pr_err(ERR_MCDR, "Fail to serialize (submsg_id) in submsg header.");
		return false;
	}

	flags |= FLAG_DATA_PAYLOAD;
	if (!mcdr_serialize_uint8_t(cdr, flags)) {
		pr_err(ERR_MCDR, "Fail to serialize (flags) in submsg header.");
		return false;
	}

	octets_to_next_header_offset = mcdr_buffer_length(cdr);

	mcdr_serialize_uint16_t(cdr, 0);

	if (!mcdr_serialize_uint16_t(cdr, extra_flags)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (extra_flags).");
		return false;
	}

	octets_to_inlineqos = 4 + 4 + 8; /* EntityIds + SequenceNumber */
	if (!mcdr_serialize_uint16_t(cdr, octets_to_inlineqos)) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (octets_to_inlineqos).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, reader_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (reader_id).");
		return false;
	}

	ret = rtps_msg_ser_entity_id(cdr, writer_id);
	if (!ret) {
		pr_err(ERR_MCDR, "Fail to serialize DATA (writer_id).");
		return false;
	}

	do {
		mcdr_copy_buffer(&cdr_iter, cdr);

		rtps_sn_increase(sn);

		ret = rtps_msg_ser_sn(&cdr_iter, sn);
		if (!ret) {
			pr_err(ERR_MCDR, "Fail to serialize DATA (sequence_number).");
			return false;
		}

		repeat = fn(&cdr_iter, arg);

		octets_to_next_header = mcdr_buffer_length(&cdr_iter) -
					octets_to_next_header_offset - 2;

		mcdr_fill_buffer_with_offset(cdr, octets_to_next_header_offset,
					&octets_to_next_header, sizeof(octets_to_next_header));
		if (!ret) {
			pr_err(ERR_MCDR, "Fail to serialize DATA (submsg_header).");
			return false;
		}

		ptcp_send_buffer_to(ptcp, mcdr_get_buffer(&cdr_iter),
					  mcdr_buffer_length(&cdr_iter),
					  loc, link_bakup);

		ptcp->send_diag_cnt++;
	} while (!repeat);

	mcdr_copy_buffer(cdr, &cdr_iter);

	return true;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
