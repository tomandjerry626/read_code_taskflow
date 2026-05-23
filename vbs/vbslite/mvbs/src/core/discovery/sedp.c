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

#define MVBSLOG_MODULE MVBSLOG_MODULE_DISCOVERY_EDP

#include "sedp.h"
#include <core/core.h>
#include <mvbs/errno.h>
#include <mvbs/utils/cdefs.h>
#include <mvbs/utils/time.h>
#include <mvbs/utils/log.h>
#include <mcdr/mcdr.h>
#include <discovery/sddp.h>
#include <discovery/sedp_agent.h>
#include <messages/message_factory.h>

#if SEDP_VERBOSE || RTPS_GLOBAL_VERBOSE
#undef MVBSLOG_LEVEL
#define MVBSLOG_LEVEL MVBSLOG_VERB
#endif

/*
 * TBD
 * 1. Must less equal to SNS_NUM_BITS
 * 2. It is best to be a multiple of 5, because 5
 *    EDP messages in mvbs exactly constitute one package.
 */
#define EDP_REQUEST_MAX_NUMBER		10

extern const struct buildin_reader dpde_readers[];
extern const struct buildin_writer dpde_writers[];

#pragma weak ptcp_remote_reader_on_change
void ptcp_remote_reader_on_change(const struct participant_proxy *ptcp_proxy,
				  const struct endpoint_info *ep_info)
{
	(void)ptcp_proxy;
	(void)ep_info;
}

#pragma weak ptcp_remote_writer_on_change
void ptcp_remote_writer_on_change(const struct participant_proxy *ptcp_proxy,
				  const struct endpoint_info *ep_info)
{
	(void)ptcp_proxy;
	(void)ep_info;
}

#pragma weak ptcp_remote_guid_on_offline
void ptcp_remote_guid_on_offline(const struct participant_proxy *ptcp_proxy,
				 const struct rtps_guid *guid)
{
	(void)ptcp_proxy;
	(void)guid;
}

static bool cdr_serialize_append_writer_edp(struct mvbs_cdr *cdr,
					    const struct writer *w,
					    const struct rtps_entity_id *sender,
					    const struct rtps_entity_id *receiver,
					    struct rtps_sn sn)
{
	const struct participant	*ptcp;
	struct mvbs_cdr			cdr_bak;
	bool ret = true;

	mcdr_copy_buffer(&cdr_bak, cdr);

	ptcp = writer_get_ptcp(w);

	/* INFO_TS submessage */
	ret = rtps_msg_add_submsg_timestamp(&cdr_bak, &ptcp->start_time);
	if (!ret) {
		return ret;
	}

	/* DATA submessage */
	ret = rtps_msg_add_submsg_writer_edp(&cdr_bak, sender, receiver, sn, w);
	if (!ret) {
		return ret;
	}

	mcdr_copy_buffer(cdr, &cdr_bak);

	return ret;
}

static bool cdr_serialize_append_reader_edp(struct mvbs_cdr *cdr,
					    const struct reader *r,
					    const struct rtps_entity_id *sender,
					    const struct rtps_entity_id *receiver,
					    struct rtps_sn sn)
{
	const struct participant	*ptcp;
	struct mvbs_cdr			cdr_bak;
	bool ret = true;

	mcdr_copy_buffer(&cdr_bak, cdr);

	ptcp = reader_get_ptcp(r);

	/* INFO_TS submessage */
	ret = rtps_msg_add_submsg_timestamp(&cdr_bak, &ptcp->start_time);
	if (!ret) {
		return ret;
	}

	/* DATA submessage */
	ret = rtps_msg_add_submsg_reader_edp(&cdr_bak, sender, receiver, sn, r);
	if (!ret) {
		return ret;
	}

	mcdr_copy_buffer(cdr, &cdr_bak);

	return ret;
}

void sedp_do_local_match(struct participant_proxy *ptcp_proxy,
			 mvbs_writer_t *w, mvbs_reader_t *r)
{
	struct writer_proxy	*wproxy = NULL;
	struct reader_proxy	*rproxy = NULL;
	struct rtps_entity_id	r_eid = { { 0 }, 0 };
	struct rtps_entity_id	w_eid = { { 0 }, 0 };
	uint8_t			durability = 0U;
	bool			reliable = 0U;

	if ((w == NULL) || (r == NULL)) {
		return;
	}

	/* For reader: Add writer_proxy */
	wproxy = writer_proxy_alloc(r);
	if (wproxy == NULL) {
		pr_err(ERR_NOMEM, "[%s] Fail to alloc writer proxy.",
						reader_get_topicname(r));
		return;
	}

	w_eid = writer_get_eid(w);
	writer_proxy_init(wproxy, ptcp_proxy, w_eid,
			  writer_get_ownership_strength(w));

	if (!reader_add_proxy(r, wproxy)) {
		pr_warn("Failed to add new match writer for [%s]",
						reader_get_topicname(r));
		goto FAIL_READER_ADD_PROXY;
	}

	reader_ownership_update(r, wproxy, true);

	reader_mark_proxy_onmatch(r, wproxy, true);

	reader_on_subscription_matched(r, true);

	/* For writer: Add reader_proxy */
	rproxy = reader_proxy_alloc(w);
	if (rproxy == NULL) {
		pr_err(ERR_NOMEM, "[%s] Fail to alloc reader proxy.",
						writer_get_topicname(w));
		goto FAIL_WRITER_ALLOC_PROXY;
	}

	reliable   = reader_get_reliability_kind(r) == (uint16_t)RELIABLE;
	durability = (uint8_t)reader_get_durability_kind(r);

	r_eid = reader_get_eid(r);

	reader_proxy_init(rproxy, ptcp_proxy, r_eid, reliable, durability);

	if (!writer_add_proxy(w, rproxy)) {
		pr_warn("Failed to add new match reader for [%s]",
						writer_get_topicname(w));
		goto FAIL_WRITER_ADD_PROXY;
	}

	writer_mark_proxy_onmatch(w, rproxy, true);

	writer_on_publication_matched(w, true);

	return;

FAIL_WRITER_ADD_PROXY:
	reader_proxy_free(rproxy);

FAIL_WRITER_ALLOC_PROXY:
FAIL_READER_ADD_PROXY:
	writer_proxy_free(wproxy);

	return;
}

bool sedp_remove_remote_writer(struct participant *ptcp,
			       struct participant_proxy *ptcp_proxy,
			       struct rtps_entity_id writer_eid)
{
	mvbs_reader_t	*r = NULL;

	if ((ptcp == NULL) && (ptcp_proxy == NULL)) {
		return false;
	}

	ptcp_foreach_reader(ptcp, r) {
		if (reader_remove_proxy(r, ptcp_proxy, writer_eid)) {
			return true;
		}
	}

	pr_debug("Fail to find the writer_proxy with this id.");
	return false;
}

void sedp_remove_remote_reader(struct participant *ptcp,
			       const struct participant_proxy *ptcp_proxy,
			       struct rtps_entity_id reader_eid)
{
	mvbs_writer_t	*w = NULL;

	if ((ptcp == NULL) && (ptcp_proxy == NULL)) {
		return;
	}

	ptcp_foreach_writer(ptcp, w) {
		if (writer_remove_proxy(w, ptcp_proxy, reader_eid)) {
			return;
		}
	}

	pr_err(ERR_NOENT, "Fail to find the reader_proxy with this id.");
}

int32_t sedp_add_writer(struct participant *ptcp, mvbs_writer_t *w, int16_t idx)
{
	(void)ptcp;
	(void)w;
	(void)idx;

	pr_verb("Added new change to sedp PubWriter.");

	return 0;
}

int32_t sedp_add_reader(struct participant *ptcp, mvbs_reader_t *r, int16_t idx)
{
	(void)ptcp;
	(void)r;
	(void)idx;

	pr_verb("Added new change to sedp_pubwriter.");

	return 0;
}

static bool cdr_serialize_append_offline_edp(struct mvbs_cdr *cdr,
				     const struct rtps_entity_id *sender,
				     const struct rtps_entity_id *receiver,
				     struct rtps_sn sn,
				     struct rtps_guid_prefix *guid,
				     struct rtps_entity_id  offline_eid)
{
	struct mvbs_time	offline_time;
	struct mvbs_cdr		cdr_bak;
	bool ret = true;

	mcdr_copy_buffer(&cdr_bak, cdr);

	mvbs_get_time(&offline_time.seconds, &offline_time.nanosec);

	/* INFO_TS submessage */
	ret = rtps_msg_add_submsg_timestamp(&cdr_bak, &offline_time);
	if (!ret) {
		return ret;
	}

	/* DATA submessage */
	ret = rtps_msg_add_submsg_data_sedp_offline_edp(&cdr_bak, sender,
					receiver, sn, guid, offline_eid);
	if (!ret) {
		return ret;
	}

	mcdr_copy_buffer(cdr, &cdr_bak);

	return ret;
}

bool sedp_delete_writer(struct participant *ptcp, mvbs_writer_t *w)
{
	static struct rtps_sn sn = {
		.high = -1,
		.low  = 0U,
	};

	struct mvbs_cdr		*cdr;
	struct reader_proxy	*proxy;
	struct rtps_entity_id	subwriter_eid;
	struct rtps_entity_id	subreader_eid;
	locator_t		*loc;
	bool			ret = true;
	uint32_t		token_start_pos = 0;
	uint32_t		buffer_length = 0;

	if ((ptcp == NULL) || (w == NULL)) {
		pr_err(ERR_INVALID, "Invaild parameter.\n");
		return false;
	}

	subwriter_eid = ENTITYID_SEDP_BUILTIN_PUBLICATIONS_WRITER;
	subreader_eid = ENTITYID_SEDP_BUILTIN_PUBLICATIONS_READER;

	cdr  = ptcp_get_tx_buffer(ptcp);
#if 0
	/* The EDP Cache Change has been removed. */
	ret = writer_del_cache(psedp->buildin_eps.sedp_pubwriter,
			pwriter->sedp_seq_num);
	if (!ret) {
		pr_err(ERR_FAULT, "Delete writer cache failed\n");
		return false;
	}
#endif

	if (rtps_sn_equal(&sn, &RTPS_SN_UNKNOWN)) {
		rtps_sn_set_value(&sn,
				(int64_t)ptcp_get_max_user_writers(ptcp));
	}

	rtps_sn_increase(&sn);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	/* INFO_AUTHTOKEN submessage */
	ret = rtps_msg_init_info_authtoken(cdr, &token_start_pos, ptcp);
	if (!ret) {
		return ret;
	}

	ret = cdr_serialize_append_offline_edp(cdr, &subwriter_eid,
					       &subreader_eid, sn,
					       &ptcp->guid_prefix,
					       writer_get_eid(w));
	if (!ret) {
		return false;
	}

	buffer_length = mcdr_buffer_length(cdr);

	writer_foreach_proxy(w, proxy) {
		/* Modify authtoken */
		rtps_msg_update_info_authtoken(cdr, token_start_pos, ptcp,
						       proxy->ptcp_proxy);

#if 1	/* unicast */
		loc = ptcp_proxy_get_meta_uc_loc(proxy->ptcp_proxy);
#else	/* multicast */
		loc = ptcp_proxy_get_meta_mc_loc(proxy->ptcp_proxy);
#endif
		(void)ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
						buffer_length,
						loc, false);
	}

	return true;
}

bool sedp_delete_reader(struct participant *ptcp, mvbs_reader_t *r)
{
	/* FIXME: SEQUENCENUMBER_UNKNOWN */
	static struct rtps_sn sn = {
		.high = -1,
		.low  = 0U,
	};

	struct mvbs_cdr		*cdr;
	struct rtps_entity_id	subwriter_eid;
	struct rtps_entity_id	subreader_eid;
	struct writer_proxy	*proxy;
	locator_t		*loc;
	bool			ret = true;
	uint32_t		token_start_pos = 0;
	uint32_t		buffer_length = 0;

	if ((ptcp == NULL) || (r == NULL)) {
		pr_err(ERR_INVALID, "Invaild parameter.\n");
		return false;
	}

	subwriter_eid = ENTITYID_SEDP_BUILTIN_SUBSCRIPTIONS_WRITER;
	subreader_eid = ENTITYID_SEDP_BUILTIN_SUBSCRIPTIONS_READER;

	cdr  = ptcp_get_tx_buffer(ptcp);
#if 0
	/* The EDP Cache Change has been removed. */
	ret = writer_del_cache(psedp->buildin_eps.sedp_subwriter,
						preader->sedp_seq_num);
	if (!ret) {
		pr_err(ERR_FAULT, "Delete reader cache failed\n");
		return false;
	}
#endif
	if (rtps_sn_equal(&sn, &RTPS_SN_UNKNOWN)) {
		rtps_sn_set_value(&sn,
				(int64_t)ptcp_get_max_user_readers(ptcp));
	}

	rtps_sn_increase(&sn);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	/* INFO_AUTHTOKEN submessage */
	ret = rtps_msg_init_info_authtoken(cdr, &token_start_pos, ptcp);
	if (!ret) {
		return ret;
	}

	ret = cdr_serialize_append_offline_edp(cdr, &subwriter_eid,
					       &subreader_eid, sn,
					       &ptcp->guid_prefix,
					       reader_get_eid(r));
	if (!ret) {
		return false;
	}

	buffer_length = mcdr_buffer_length(cdr);

	reader_foreach_proxy(r, proxy) {
		/* Modify authtoken */
		rtps_msg_update_info_authtoken(cdr, token_start_pos, ptcp,
					       proxy->ptcp_proxy);

#if 1	/* unicast */
		loc = ptcp_proxy_get_meta_uc_loc(proxy->ptcp_proxy);
#else	/* multicast */
		loc = ptcp_proxy_get_meta_mc_loc(proxy->ptcp_proxy);
#endif
		(void)ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
						buffer_length,
						loc, false);
	}

	return true;
}

static void sedp_ep_match_post(struct participant *ptcp,
			       const struct endpoint_info *ep_info)
{
	(void)(ep_info);

	if (ptcp->first_topic_match) {
		return;
	}

	mvbs_get_time(&ptcp->first_topic_match_t.seconds,
		      &ptcp->first_topic_match_t.nanosec);

	ptcp->first_topic_match = true;
}

static void sedp_new_pub_process(struct participant *ptcp,
				 participant_proxy_t *ptcp_proxy,
				 const struct endpoint_info *ep_info)
{
	struct writer_proxy *wproxy;
	mvbs_reader_t *r;

	pr_debug("Remote Writer: %s/%s", string_or_null(ep_info->topic_name),
					 string_or_null(ep_info->type_name));

	r = ptcp_get_matching_reader(ptcp, ep_info);
	if (r == NULL) {
		pr_debug("Fail to find a matched reader [%s, %s]",
					string_or_null(ep_info->topic_name),
					string_or_null(ep_info->type_name));

		return;
	}

	wproxy = reader_get_proxy(r, ptcp_proxy, ep_info->ep_guid.eid);
	if (wproxy != NULL) {
		pr_debug("%s: %s:" ENTITY_ID_FMT " has already matched",
						reader_get_topicname(r),
						wproxy->ptcp_proxy->ptcp_name,
						ENTITY_ID_PARTS(wproxy->eid));
		return;
	}

	wproxy = writer_proxy_alloc(r);
	if (wproxy == NULL) {
		pr_err(ERR_NOMEM, "[%s] Fail to alloc wproxy for [%s]",
						reader_get_topicname(r),
						ptcp_proxy_get_name(ptcp_proxy));
		return;
	}

	writer_proxy_init(wproxy, ptcp_proxy, ep_info->ep_guid.eid,
					      ep_info->ownership_strength);

	if (!reader_add_proxy(r, wproxy)) {
		writer_proxy_free(wproxy);

		pr_err(ERR_FAULT, "[%s] Failed to add new match writer.",
						reader_get_topicname(r));
		return;
	}

	pr_debug("%s: has new wproxy: %s:" ENTITY_ID_FMT,
					reader_get_topicname(r),
					wproxy->ptcp_proxy->ptcp_name,
					ENTITY_ID_PARTS(wproxy->eid));

	reader_ownership_update(r, wproxy, true);

	reader_on_subscription_matched(r, true);

	reader_mark_proxy_onmatch(r, wproxy, true);

	sedp_ep_match_post(ptcp, ep_info);
}

static void sedp_new_sub_process(struct participant *ptcp,
				 participant_proxy_t *ptcp_proxy,
				 const endpoint_info_t *ep_info)
{
	const struct rtps_guid	*id;
	struct reader_proxy	*rproxy;
	mvbs_writer_t		*w;

	bool reliable;

	pr_debug("Remote Reader: %s/%s", string_or_null(ep_info->topic_name),
					 string_or_null(ep_info->type_name));

	w = ptcp_get_matching_writer(ptcp, ep_info);
	if (w == NULL) {
		pr_debug("Fail to find a matched writer [%s, %s]",
					string_or_null(ep_info->topic_name),
					string_or_null(ep_info->type_name));
		return;
	}

	id = &ep_info->ep_guid;

	rproxy = writer_get_proxy(w, ptcp_proxy, id->eid);
	if (rproxy != NULL) {
		pr_debug("%s: %s:" ENTITY_ID_FMT " has already matched",
						writer_get_topicname(w),
						rproxy->ptcp_proxy->ptcp_name,
						ENTITY_ID_PARTS(rproxy->eid));
		return;
	}

	rproxy = reader_proxy_alloc(w);
	if (rproxy == NULL) {
		pr_err(ERR_NOMEM, "[%s] Fail to alloc rproxy for [%s]",
						writer_get_topicname(w),
						ptcp_proxy_get_name(ptcp_proxy));
		return;
	}

	reliable = ep_info->qos.reliability_kind == (uint16_t)RELIABLE;

	reader_proxy_init(rproxy, ptcp_proxy, id->eid, reliable,
				(uint8_t)ep_info->qos.durability_kind);

	writer_add_proxy(w, rproxy);

	pr_debug("%s: has new rproxy: %s:" ENTITY_ID_FMT,
					writer_get_topicname(w),
					rproxy->ptcp_proxy->ptcp_name,
					ENTITY_ID_PARTS(rproxy->eid));

	writer_mark_proxy_onmatch(w, rproxy, true);

	writer_on_publication_matched(w, true);

	sedp_ep_match_post(ptcp, ep_info);
}

static void remove_remote_writer(participant_t *ptcp, endpoint_info_t *info)
{
	struct rtps_guid *guid;
	participant_proxy_t *ptcp_proxy;

	guid = &info->guid_from_key_hash;

	ptcp_proxy = ptcp_get_proxy_with_guid_prefix(ptcp, &guid->prefix);
	if (ptcp_proxy == NULL) {
		pr_err(ERR_NOENT, "Fail to find ptcp_proxy with this id.");
		return;
	}

	sedp_remove_remote_writer(ptcp, ptcp_proxy, guid->eid);
}

void pub_reader_on_data(const struct buildin_reader *r,
			struct participant_proxy *ptcp_proxy,
			const struct submessage_data *msg,
			const struct submessage_data_extra *extra)
{
	struct buildin_writer_proxy *pub_reader;
	participant_proxy_t	*proxy;
	struct participant	*ptcp;
	struct rtps_guid	guid;
	struct endpoint_info	ep_info;
	struct mvbs_cdr		cdr;

	uint32_t		status_info;
	bool			ret;

	locator_t		*loc = NULL;

	(void)r;

	pub_reader = &ptcp_proxy->sddp_proxies.pub_reader;

	/*
	 * In DServer Protocal, 'ptcp_proxy' represent DServer
	 */
	if (buildin_writer_proxy_test_sn(pub_reader, &msg->writer_sn)) {
		return;
	}

	ptcp = extra->ptcp;

	mcdr_init_buffer(&cdr, extra->data, extra->size);

	if ((msg->header.flags & (uint8_t)FLAG_INLINE_QOS) != 0U) {
		status_info = cdr_deserialize_inlineqos(&cdr, &guid);

		/* Offline EDP */
		if (status_info != 0) {
			/*
			 * In DServer:
			 *	'ptcp_proxy' represents Dserver
			 *	'ptcp_proxy' !=  'proxy'
			 *	'proxy' represents Dclient
			 * In SIMPLE:
			 *	'ptcp_proxy' ==  'proxy'
			 */
			proxy = ptcp_get_proxy_with_guid_prefix(ptcp, &guid.prefix);

			if (proxy == NULL) {
				pr_warn("%s fail to find ptcp proxy in inline qos EDP(w),guid prefix = "
					GUID_PREFIX_FMT,
				       ptcp_get_name(ptcp),
				       GUID_PREFIX_PARTS(guid.prefix.id));
				return;
			}

			pr_debug("offline EDP(w): ptcp_proxy = " GUID_PREFIX_FMT
				"proxy = " GUID_PREFIX_FMT,
				GUID_PREFIX_PARTS(ptcp_proxy->guid.prefix.id),
				GUID_PREFIX_PARTS(proxy->guid.prefix.id));

			pr_debug("%s get offline writer, ptcp proxy name = %s",
				ptcp_get_name(ptcp), ptcp_proxy_get_name(proxy));

			if (sedp_remove_remote_writer(ptcp, proxy, guid.eid)) {
				/*
				 * If it's an offline packet, its SN needs to be
				 * acknowledged.
				 * If find the proxy, it means this offline
				 * packet is effective.
				 */
				ptcp_remote_guid_on_offline(proxy, &guid);

				buildin_writer_proxy_update_recv_map(pub_reader,
						rtps_sn_to_int64(&msg->writer_sn));
			}
		}

		if (mcdr_buffer_remaining(&cdr) <= 0) {
			return;
		}
	}

	msg_deser_config_opts(&cdr);

	mvbs_memzero((void *)&ep_info, sizeof(ep_info));

	/* EDP shouldn't be sent by local buffer */
	ret = sedp_edp_deserialize(&cdr, &ep_info, ptcp);
	if (!ret) {
		pr_err(ERR_NOENT,
		       "%s fail to deserialize EDP(w) of remote writer in %s " GUID_PREFIX_FMT,
		       ptcp_get_name(ptcp), string_or_null(ep_info.topic_name),
		       GUID_PREFIX_PARTS(ep_info.ep_guid.prefix.id));
		return;
	}

	proxy = ptcp_get_proxy_with_guid_prefix(ptcp, &ep_info.ep_guid.prefix);
	if (proxy == NULL) {
		pr_debug("%s fail to find ptcp proxy of EDP(w) in %s " GUID_PREFIX_FMT,
			ptcp_get_name(ptcp), string_or_null(ep_info.topic_name),
			GUID_PREFIX_PARTS(ep_info.ep_guid.prefix.id));

		return;
	}

	pr_debug("DATA(w) : rtps hdr proxy name = %s", ptcp_proxy_get_name(ptcp_proxy));
	pr_debug("DATA(w) : payload proxy name = %s", ptcp_proxy_get_name(proxy));

	ptcp_remote_writer_on_change(proxy, &ep_info);

	if (ep_info.status_info > 0u) {
		pr_info("%s: remote writer in [%s] go to offline" GUID_PREFIX_FMT,
			ptcp_get_name(ptcp), string_or_null(ep_info.topic_name),
			GUID_PREFIX_PARTS(ep_info.ep_guid.prefix.id));

		remove_remote_writer(ptcp, &ep_info);

		buildin_writer_proxy_update_recv_map(pub_reader,
				rtps_sn_to_int64(&msg->writer_sn));

		return;
	}

	if (ptcp_proxy_is_dserver(ptcp_proxy)) {
		if (!locator_has_valid_kind(&ep_info.uc)) {
			pr_info("DServer [%s] send [%s] EDP(w) hasn't invalid unicast locator.",
				ptcp_proxy_get_name(proxy),
				string_or_null(ep_info.topic_name));
		} else {
			loc = ptcp_proxy_get_user_uc_loc(proxy);
			mvbs_memcpy(loc, &ep_info.uc, sizeof(*loc));

			loc = ptcp_proxy_get_meta_uc_loc(proxy);
			mvbs_memcpy(loc, &ep_info.uc, sizeof(*loc));

			ep_info.ptcp_proxy = proxy;

			sedp_new_pub_process(ptcp, proxy, &ep_info);
		}
	} else {
		ep_info.ptcp_proxy = proxy;

		sedp_new_pub_process(ptcp, proxy, &ep_info);
	}

	/*
	 * Update RTPS hdr proxy's bitmap in DServer
	 */
	pr_debug("[%s]'s proxy [%s]: update bitmap", r->name,
						ptcp_proxy_get_name(proxy));

	buildin_writer_proxy_update_recv_map(pub_reader,
			rtps_sn_to_int64(&msg->writer_sn));

#if 0
	buildin_writer_proxy_refine(pub_reader);
#endif
}

static void remove_remote_reader(participant_t *ptcp, endpoint_info_t *info)
{
	struct rtps_guid *guid;
	participant_proxy_t *ptcp_proxy;

	guid = &info->guid_from_key_hash;

	ptcp_proxy = ptcp_get_proxy_with_guid_prefix(ptcp, &guid->prefix);
	if (ptcp_proxy == NULL) {
		pr_err(ERR_NOENT, "Fail to find ptcp_proxy with this id.");
		return;
	}

	sedp_remove_remote_reader(ptcp, ptcp_proxy, guid->eid);
}

void sub_reader_on_data(const struct buildin_reader *r,
			struct participant_proxy *ptcp_proxy,
			const struct submessage_data *msg,
			const struct submessage_data_extra *extra)
{
	participant_proxy_t	*proxy;
	struct participant	*ptcp;
	struct endpoint_info	ep_info;
	struct mvbs_cdr		cdr;
	struct rtps_guid	guid;
	uint32_t		status_info;
	bool			ret;
	locator_t		*loc = NULL;

	(void)r;
	(void)ptcp_proxy;
	(void)msg;

	if (buildin_writer_proxy_test_sn(&ptcp_proxy->sddp_proxies.sub_reader,
					 &msg->writer_sn)) {
		return;
	}

	ptcp = extra->ptcp;

	mcdr_init_buffer(&cdr, extra->data, extra->size);

	if ((msg->header.flags & (uint8_t)FLAG_INLINE_QOS) != 0U) {
		status_info = cdr_deserialize_inlineqos(&cdr, &guid);

		/* Offline EDP */
		if (status_info != 0) {
			/*
			 * In DServer:
			 *	'ptcp_proxy' represents Dserver
			 *	'ptcp_proxy' !=  'proxy'
			 *	'proxy' represents Dclient
			 * In SIMPLE:
			 *	'ptcp_proxy' ==  'proxy'
			 */
			proxy = ptcp_get_proxy_with_guid_prefix(ptcp, &guid.prefix);

			if (proxy == NULL) {
				pr_err(ERR_NOENT,
				       "%s fail to find ptcp proxy in inline qos EDP(r),guid prefix = "
					GUID_PREFIX_FMT,
				       ptcp_get_name(ptcp),
				       GUID_PREFIX_PARTS(guid.prefix.id));
				return;
			}

			pr_info("offline EDP(r): ptcp_proxy = " GUID_PREFIX_FMT
				"proxy = " GUID_PREFIX_FMT,
				GUID_PREFIX_PARTS(ptcp_proxy->guid.prefix.id),
				GUID_PREFIX_PARTS(proxy->guid.prefix.id));

			pr_info("%s get offline reader, ptcp proxy name = %s",
				ptcp_get_name(ptcp),
				ptcp_proxy_get_name(proxy));

			ptcp_remote_guid_on_offline(proxy, &guid);

			sedp_remove_remote_reader(ptcp, proxy, guid.eid);

			/*
			 * If it's an offline packet, its SN needs to be
			 * acknowledged.
			 */
			buildin_writer_proxy_update_recv_map(
				&ptcp_proxy->sddp_proxies.sub_reader,
				rtps_sn_to_int64(&msg->writer_sn));
		}

		if (mcdr_buffer_remaining(&cdr) <= 0) {
			return;
		}
	}

	msg_deser_config_opts(&cdr);

	mvbs_memzero((void *)&ep_info, sizeof(ep_info));

	/* EDP shouldn't be sent by local buffer */
	ret = sedp_edp_deserialize(&cdr, &ep_info, ptcp);
	if (!ret) {
		pr_err(ERR_NOENT,
		       "%s fail to deserialize EDP(r) of remote reader in %s." GUID_PREFIX_FMT,
		       ptcp_get_name(ptcp), string_or_null(ep_info.topic_name),
		       GUID_PREFIX_PARTS(ep_info.ep_guid.prefix.id));
		return;
	}

	proxy = ptcp_get_proxy_with_guid_prefix(ptcp, &ep_info.ep_guid.prefix);
	if (proxy == NULL) {
		pr_debug(
			"%s fail to find ptcp proxy of EDP(r). %s" GUID_PREFIX_FMT,
			ptcp_get_name(ptcp), string_or_null(ep_info.topic_name),
			GUID_PREFIX_PARTS(ep_info.ep_guid.prefix.id));
		return;
	}

	pr_debug("DATA(r) : rtps hdr proxy name = %s", ptcp_proxy_get_name(ptcp_proxy));
	pr_debug("DATA(r) : payload proxy name = %s", ptcp_proxy_get_name(proxy));

	ptcp_remote_reader_on_change(proxy, &ep_info);

	if (ep_info.status_info > 0U) {
		pr_info("%s: remote reader in [%s] go to offline" GUID_PREFIX_FMT,
			ptcp_get_name(ptcp), string_or_null(ep_info.topic_name),
			GUID_PREFIX_PARTS(ep_info.ep_guid.prefix.id));

		remove_remote_reader(ptcp, &ep_info);

		buildin_writer_proxy_update_recv_map(&ptcp_proxy->sddp_proxies.sub_reader,
					     rtps_sn_to_int64(&msg->writer_sn));

		return;
	}

	if (ptcp_proxy_is_dserver(ptcp_proxy)) {
		if (!locator_has_valid_kind(&ep_info.uc)) {
			pr_info("DServer [%s] send [%s] EDP(r) hasn't invalid unicast locator.",
				ptcp_proxy_get_name(proxy),
				string_or_null(ep_info.topic_name));
		} else {
			loc = ptcp_proxy_get_user_uc_loc(proxy);
			mvbs_memcpy(loc, &ep_info.uc, sizeof(*loc));

			loc = ptcp_proxy_get_meta_uc_loc(proxy);
			mvbs_memcpy(loc, &ep_info.uc, sizeof(*loc));

			ep_info.ptcp_proxy = proxy;

			sedp_new_sub_process(ptcp, proxy, &ep_info);
		}

	} else {
		ep_info.ptcp_proxy = proxy;

		sedp_new_sub_process(ptcp, proxy, &ep_info);
	}

	/*
	 * Update RTPS hdr proxy's bitmap in DServer
	 */
	pr_debug("[%s]'s proxy [%s]: update bitmap", r->name,
						ptcp_proxy_get_name(proxy));

	buildin_writer_proxy_update_recv_map(&ptcp_proxy->sddp_proxies.sub_reader,
					     rtps_sn_to_int64(&msg->writer_sn));
}

/*
 * Update the bitmap logic to ensure that start_sn always points to
 * the first sequence number that has not yet been received.
 */
static bool build_writer_proxy_update_bitmap(struct buildin_writer_proxy *wproxy)
{
	int64_t index = 0;
	int64_t uplimit = 0;
	ulong_t *bitmap = NULL;

	if (wproxy == NULL) {
		return false;
	}

	bitmap = wproxy->recv_map;
	uplimit = sizeof(wproxy->recv_map) * 8;

	index = find_first_zero_bit_be(bitmap, wproxy->avail_bits);

	if (index == 0) {
		return true;
	}

	if (index < (int64_t)wproxy->avail_bits) {
		/*
		 * writer_proxy bitmap's range is [base, base + wproxy->avail_bits - 1]
		 */
		wproxy->avail_bits -= (int16_t)index;
		wproxy->start_sn += index;
		bitmap_shift_left_be(bitmap, bitmap, (size_t)index, (size_t)uplimit);
	} else {
		wproxy->avail_bits = 1;
		wproxy->start_sn += index;
		mvbs_memzero(bitmap, sizeof(wproxy->recv_map));
	}

	return true;
}

int64_t build_writer_proxy_get_start_sn(struct buildin_writer_proxy *wproxy)
{
	if (wproxy == NULL) {
		return -1;
	}

	return wproxy->start_sn;
}

bool build_writer_proxy_set_start_sn(struct buildin_writer_proxy *wproxy,
					    int64_t fisrt_miss)
{
	int64_t offset = 0;
	int64_t max_sn = 0;
	int64_t base = build_writer_proxy_get_start_sn(wproxy);
	ulong_t *bitmap = wproxy->recv_map;
	int64_t uplimit = sizeof(wproxy->recv_map) * 8;

	/*
	 * If new first_miss is less than base, return early;
	 * update not necessary.
	 */
	if (fisrt_miss <= base) {
		return false;
	}

	max_sn = build_writer_proxy_get_max_sn(wproxy);

	if (fisrt_miss <= max_sn) {
		offset = fisrt_miss - base;
		wproxy->avail_bits -= (int16_t)offset;
		wproxy->start_sn += offset;

		bitmap_shift_left_be(bitmap, bitmap, (size_t)offset, (size_t)uplimit);

		build_writer_proxy_update_bitmap(wproxy);
	} else {
		/*
		 * If new first_miss is greater than max_sn, reset the bitmap
		 * and set start_sn to first_miss.
		 */
		wproxy->avail_bits = 1;
		wproxy->start_sn = fisrt_miss;
		mvbs_memzero(bitmap, sizeof(wproxy->recv_map));
	}

	return true;
}

int64_t build_writer_proxy_get_max_sn(struct buildin_writer_proxy *wproxy)
{
	int64_t max_sn = 0;

	if (wproxy != NULL) {
		max_sn = wproxy->start_sn + wproxy->avail_bits - 1;
	}

	return max_sn;
}

static inline int64_t build_writer_proxy_max_valid_sn(struct buildin_writer_proxy *wproxy)
{
	int64_t max_sn = 0;

	if (wproxy != NULL) {
		max_sn = wproxy->start_sn + 255;
	}

	return max_sn;
}

void build_writer_proxy_set_max_sn(struct buildin_writer_proxy *wproxy, int64_t recv_sn)
{
	int64_t offset = 0;
	int64_t uplimit = (sizeof(wproxy->recv_map) * 8);

	if (recv_sn < wproxy->start_sn) {
		return;
	}

	offset = recv_sn - wproxy->start_sn + 1;
	if (offset <= uplimit) {
		wproxy->avail_bits = (int16_t)offset;
	} else {
		wproxy->avail_bits = (int16_t)uplimit;
	}
}

int8_t buildin_writer_proxy_update_recv_map(struct buildin_writer_proxy *wproxy,
					  const int64_t recv_sn)
{
	int64_t	start_sn			= 0;
	int64_t	max_sn			= 0;
	int64_t	offset			= 0;
	uint16_t bitmap_size		= 0U;
	ulong_t *recv_map		= NULL;

	if (wproxy == NULL) {
		return -ERR_INVALID;
	}

	start_sn	= build_writer_proxy_get_start_sn(wproxy);
	bitmap_size	= sizeof(wproxy->recv_map) * 8;
	recv_map	= wproxy->recv_map;

	/* Case1: recv_sn < start_sn */
	if (recv_sn < start_sn) {
		return 0;
	}

    /*
     * 1) The SN in the EDP DATA message shouldn't > the upper limit
     *    described by the bitmap, otherwise, it is considered invalid.
     *
     *    |                     |sn ---> invalid
     *     ^                   ^
     *     |                   |
     *    start_sn     start_sn + bitmap_size
     *
     * 2) When the SN range of described by a GAP message exceed the SN
     *    region described by the bitmap, the part exceed will be ignored.
     *    Anyway, the windows SN of bitmap shouldn't be updated in the
     *    handling of GAP.
     */
	offset = recv_sn - start_sn;

    /* Case2: recv_sn > start_sn + numbits - 1 */
	if (offset >= bitmap_size) {
		pr_debug("Can not set in received bitmap,"
			 "offset = %ld, recv_sn=%ld, base=%ld",
			 (uint32_t)offset, (uint32_t)recv_sn, (uint32_t)start_sn);

		/* If it exceeds the maximum representable limit, only set max_sn. */
		build_writer_proxy_set_max_sn(wproxy, recv_sn);

		return -ERR_FAULT;
	}

	/* Case3: start_sn <= recv_sn <=  start_sn + numbits - 1 */
	max_sn = build_writer_proxy_get_max_sn(wproxy);
	if (recv_sn > max_sn) {
		build_writer_proxy_set_max_sn(wproxy, recv_sn);
	}

	bitmap_set_bit_be((size_t)offset, recv_map);

	if (recv_sn == start_sn) {
		build_writer_proxy_update_bitmap(wproxy);
	}

	return 1;
}

void pub_reader_on_gap(const struct buildin_reader *r,
		       struct participant_proxy *ptcp_proxy,
		       const struct submessage_gap *msg)
{
	int64_t				start_sn = 0;
	int64_t				base_sn = 0;
	struct buildin_writer_proxy	*wproxy = NULL;

	if ((r == NULL) || (ptcp_proxy == NULL) || (msg == NULL)) {
		return;
	}

	wproxy = &ptcp_proxy->sddp_proxies.pub_reader;

	/* Update only based on the range [base, max_sn] */
	start_sn = rtps_sn_to_int64(&msg->gap_start);
	base_sn  = rtps_sn_to_int64(&msg->gap_list.base);

	while (start_sn < base_sn) {
		if (buildin_writer_proxy_update_recv_map(wproxy, start_sn) ==
		    -ERR_FAULT) {
			break;
		}

		start_sn++;
	}

	for (uint32_t i = 0; i < msg->gap_list.num_bits; i++) {
		if (base_sn > build_writer_proxy_max_valid_sn(wproxy)) {
			return;
		}

		/* if bit is 1, set the corresponding sn in the bitmap to 1 */
		if (rtps_sn_set_is_valid(&msg->gap_list, i)) {
			(void)buildin_writer_proxy_update_recv_map(wproxy, base_sn);
		} else {
			/* If the bit is 0, determine whether to update the upper limit max_sn
			 * max_sn upper limit is start_sn + 256 - 1 */
			build_writer_proxy_set_max_sn(wproxy, base_sn);
		}

		base_sn++;
	}

	return;
}

void sub_reader_on_gap(const struct buildin_reader *r,
		       struct participant_proxy *ptcp_proxy,
		       const struct submessage_gap *msg)
{
	int64_t				start_sn = 0;
	int64_t				base_sn = 0;
	struct buildin_writer_proxy	*wproxy = NULL;

	if (r == NULL) {
		return;
	}

	if ((msg == NULL) || (ptcp_proxy == NULL)) {
		return;
	}

	wproxy = &ptcp_proxy->sddp_proxies.sub_reader;

	start_sn = rtps_sn_to_int64(&msg->gap_start);
	base_sn  = rtps_sn_to_int64(&msg->gap_list.base);

	while (start_sn < base_sn) {
		if (buildin_writer_proxy_update_recv_map(wproxy, start_sn) ==
		    -ERR_FAULT) {
			break;
		}

		start_sn++;
	}

	for (uint32_t i = 0; i < msg->gap_list.num_bits; i++) {
		if (base_sn > build_writer_proxy_max_valid_sn(wproxy)) {
			return;
		}

		/* if bit is 1, set the corresponding sn in the bitmap to 1 */
		if (rtps_sn_set_is_valid(&msg->gap_list, i)) {
			(void)buildin_writer_proxy_update_recv_map(wproxy, base_sn);
		} else {
			/* If the bit is 0, determine whether to update the upper limit max_sn
			 * max_sn upper limit is start_sn + 256 - 1 */
			build_writer_proxy_set_max_sn(wproxy, base_sn);
		}

		base_sn++;
	}

	return;
}

static void ptcp_proxy_ep_match_post(struct participant_proxy *ptcp_proxy)
{
	struct participant		*ptcp = NULL;

	ptcp = ptcp_proxy_get_ptcp(ptcp_proxy);
	if (ptcp->first_proxy_match_done) {
		return;
	}

	/* This hook only for vbslite */
	if (!ptcp_proxy_is_vbslite(ptcp_proxy)) {
		return;
	}

	if ((ptcp_proxy->pub_reader_edp_completed) &&
	    (ptcp_proxy->sub_reader_edp_completed)) {
		mvbs_get_time(&ptcp->first_vbslite_match_done_t.seconds,
			      &ptcp->first_vbslite_match_done_t.nanosec);

		pr_info("%s: all topic match time: %u.%09us",
			ptcp_proxy_get_name(ptcp_proxy),
			(uint32_t)ptcp->first_vbslite_match_done_t.seconds,
			ptcp->first_vbslite_match_done_t.nanosec);

		ptcp->first_proxy_match_done = true;
	}
}

/*
 * To simplify the built-in nodes:
 * start_sn is the first one.
 * avail_bits indicates how many topics there are.
 * recv_map represents the parts that have not been received after start_sn.
 */
void pub_reader_on_heartbeat(const struct buildin_reader *r,
			     struct participant_proxy *ptcp_proxy,
			     const struct submessage_heartbeat *msg)
{
	struct buildin_writer_proxy	*proxy = NULL;
	int64_t				first_sn = -1;
	int64_t				last_sn = -1;
	int64_t				proxy_max_sn = 0;

	proxy = &ptcp_proxy->sddp_proxies.pub_reader;

	pr_debug("[%s] pub > hb msg:{%d, %d-%u, %d-%u}; {%d, %d:%d}",
		 ptcp_proxy_get_name(ptcp_proxy), msg->count,
		 msg->first_sn.high, msg->first_sn.low, msg->last_sn.high,
		 msg->last_sn.low, proxy->heartbeat_count, proxy->start_sn,
		 proxy->avail_bits);

	if (msg->count <= proxy->heartbeat_count) {
		return;
	}

	proxy->heartbeat_count = msg->count;

	first_sn = rtps_sn_to_int64(&msg->first_sn);
	last_sn  = rtps_sn_to_int64(&msg->last_sn);

	pr_debug("(%s): Get a heartbeat: %ld:%ld", r->name,
				(uint32_t)first_sn, (uint32_t)last_sn);

	/* rtps v2.5 - 8.3.8.6.2
	 * "first_sn - 1 == last_sn" means all samples up to last_sn have been
	 *  acknowledged
	 */
	if (first_sn - 1 == last_sn) {
		build_writer_proxy_set_start_sn(proxy, first_sn);

		return;
	}

	/*
	 * If the first_sn of a new heartbeat sent is greater than the
	 * start_sn in writer_proxy, then all sequence numbers before
	 * the received first_sn are considered acknowledged.
	 */
	if (first_sn > build_writer_proxy_get_start_sn(proxy)) {
		build_writer_proxy_set_start_sn(proxy, first_sn);
	}

	proxy_max_sn = build_writer_proxy_get_max_sn(proxy);

	if ((proxy_max_sn == 0) || last_sn > proxy_max_sn) {
		build_writer_proxy_set_max_sn(proxy, last_sn);
	}

	/*
	 * For heartbeats received before start_sn,
	 * respond with a forward ACK for confirmation.
	 */
	if (last_sn < build_writer_proxy_get_start_sn(proxy)) {
		pub_reader_send_ack(ptcp_proxy, build_writer_proxy_get_start_sn(proxy));

		if (ptcp_proxy->pub_reader_edp_completed == 0) {
			pr_info("%s: " GUID_PREFIX_FMT " has %d writers, get %d",
				ptcp_proxy_get_name(ptcp_proxy),
				GUID_PREFIX_PARTS(ptcp_proxy->guid.prefix.id),
				(uint32_t)last_sn, (uint32_t)proxy->start_sn - 1);

			ptcp_proxy->pub_reader_edp_completed = 1;
		}

		ptcp_proxy_ep_match_post(ptcp_proxy);

		return;
	}

	pr_debug("ptcp proxy: %s -> writer: %s update startSN: %d, availbits: %d",
		ptcp_proxy->ptcp_name, r->name, (uint32_t)proxy->start_sn,
		proxy->avail_bits);

	pub_reader_send_acknack(ptcp_proxy, EDP_REQUEST_MAX_NUMBER);

	return;
}

void sub_reader_on_heartbeat(const struct buildin_reader *r,
			     struct participant_proxy *ptcp_proxy,
			     const struct submessage_heartbeat *msg)
{
	struct buildin_writer_proxy	*proxy = NULL;
	int64_t				first_sn = -1;
	int64_t				last_sn = -1;
	int64_t				proxy_max_sn = 0;

	proxy = &ptcp_proxy->sddp_proxies.sub_reader;

	pr_debug("[%s] sub > hb msg:{%d, %d-%u, %d-%u}; {%d, %d:%d}",
		 ptcp_proxy_get_name(ptcp_proxy), msg->count,
		 msg->first_sn.high, msg->first_sn.low, msg->last_sn.high,
		 msg->last_sn.low, proxy->heartbeat_count, proxy->start_sn,
		 proxy->avail_bits);

	if (msg->count <= proxy->heartbeat_count) {
		return;
	}

	proxy->heartbeat_count = msg->count;

	first_sn = rtps_sn_to_int64(&msg->first_sn);
	last_sn  = rtps_sn_to_int64(&msg->last_sn);

	pr_debug("(%s): Get a heartbeat: { first: %d-%u, last: %d-%u }, count = %d",
		r->name, msg->first_sn.high, msg->first_sn.low,
			    msg->last_sn.high, msg->last_sn.low, msg->count);

	/* rtps v2.5 - 8.3.8.6.2
	 * "first_sn - 1 == last_sn" means all samples up to last_sn have been
	 * acknowledged
	 */
	if (first_sn - 1 == last_sn) {
		build_writer_proxy_set_start_sn(proxy, first_sn);

		return;
	}

	/*
	 * If the first_sn of a new heartbeat sent is greater than the
	 * start_sn in writer_proxy, then all sequence numbers before
	 * the received first_sn are considered acknowledged.
	 */
	if (first_sn > build_writer_proxy_get_start_sn(proxy)) {
		build_writer_proxy_set_start_sn(proxy, first_sn);
	}

	proxy_max_sn = build_writer_proxy_get_max_sn(proxy);

	if ((proxy_max_sn == 0) || last_sn > proxy_max_sn) {
		build_writer_proxy_set_max_sn(proxy, last_sn);
	}

	/*
	 * For heartbeats received before start_sn,
	 * respond with a forward ACK for confirmation.
	 */
	if (last_sn < build_writer_proxy_get_start_sn(proxy)) {
		sub_reader_send_ack(ptcp_proxy, build_writer_proxy_get_start_sn(proxy));

		if (ptcp_proxy->sub_reader_edp_completed == 0) {
			pr_info("%s: " GUID_PREFIX_FMT " has %d readers, get %d",
				ptcp_proxy_get_name(ptcp_proxy),
				GUID_PREFIX_PARTS(ptcp_proxy->guid.prefix.id),
				(uint32_t)last_sn, (uint32_t)proxy->start_sn - 1);

			ptcp_proxy->sub_reader_edp_completed = 1;
		}

		ptcp_proxy_ep_match_post(ptcp_proxy);

		return;
	}

	pr_debug("ptcp proxy: %s -> writer: %s update startSN: %d, availbits: %d",
		ptcp_proxy->ptcp_name, r->name, (uint32_t)proxy->start_sn,
		proxy->avail_bits);

	sub_reader_send_acknack(ptcp_proxy, EDP_REQUEST_MAX_NUMBER);

	return;
}

void pub_writer_on_acknack(const struct buildin_writer *bw,
				  struct participant_proxy *ptcp_proxy,
				  const struct submessage_acknack *msg)
{
	const struct rtps_entity_id	*w_eid;
	const struct rtps_entity_id	*r_eid;

	struct buildin_reader_proxy	*proxy;
	struct participant		*ptcp;
	struct mvbs_cdr			*cdr;
	mvbs_writer_t			*w;
	locator_t			*loc;

	struct rtps_sn			sn;

	uint32_t	i = 0;
	int64_t		base_sn = 0;
	bool		ret = false;

	proxy = &ptcp_proxy->sddp_proxies.pub_writer;

	pr_debug("[%s] pub > ack msg: {%d, base: %d-%u, bits: %d, 0x%08X}; {%d, %d:%d}",
		ptcp_proxy_get_name(ptcp_proxy), msg->count,
		msg->reader_sn_state.base.high, msg->reader_sn_state.base.low,
		msg->reader_sn_state.num_bits, msg->reader_sn_state.bitmap[0],
		proxy->acknack_count, proxy->start_sn, proxy->avail_bits);

	/* Step1: Preemptive ACK Handle, reset related counter */
	if (msg_acknack_is_preemtive(msg)) {
		proxy->start_sn		= 1;
		proxy->avail_bits	= 0;
		proxy->acknack_count	= msg->count;

		pub_writer_send_heartbeat(ptcp_proxy, false, false);

		pr_info("[%s] pub reader send a preemptive ack, reset count",
					ptcp_proxy_get_name(ptcp_proxy));

		return;
	}

	/* Step2: Filter out invalid ACKNACK package */
	if (msg->count <= proxy->acknack_count) {
		pr_debug("%s: Recv ACK CNT: %d, Last ACK CNT: %d",
						bw->name, msg->count,
						proxy->acknack_count);
		return;
	}

	proxy->acknack_count = msg->count;

	/* Step3: Re-send out lost package. */
	w_eid = &bw->eid;
	r_eid = &bw->remote_eid;

	ptcp  = ptcp_proxy_get_ptcp(ptcp_proxy);
	cdr   = ptcp_get_tx_buffer(ptcp);

	pr_debug(" --> %s: send EDP data to %s", bw->name, ptcp_proxy->ptcp_name);
#if 0
	rtps_sn_set_dump(&msg->reader_sn_state);
#endif

	base_sn = rtps_sn_to_int64(&msg->reader_sn_state.base);
	proxy->start_sn = (uint16_t)base_sn;
	loc     = ptcp_proxy_get_meta_uc_loc(ptcp_proxy);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	/* INFO_AUTHTOKEN submessage */
	rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy);

	for (i = 0; i < msg->reader_sn_state.num_bits; i++) {
		/* 0 bit indicate its related package has been received */
		if (!rtps_sn_set_is_valid(&msg->reader_sn_state, i)) {
			continue;
		}

		/* 1 bit indicate its related package should be re-send */
		rtps_sn_set_value(&sn, base_sn + i);

		w = ptcp_get_writer_by_index(ptcp, (uint16_t)base_sn + i - 1);
		if (w == NULL) {
			pr_err(ERR_FAULT, "Fail to get writer of %d",
						(uint32_t)base_sn + i - 1);
			break;
		}

		pr_verb("SN: %d, TopicName: %s", (uint32_t)base_sn+i,
						writer_get_topicname(w));

		ret = cdr_serialize_append_writer_edp(cdr, w, w_eid, r_eid, sn);

		if (!ret) {
			(void)ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
						mcdr_buffer_length(cdr), loc,
						bw->backup_link_enabled);

			ptcp->send_edp_cnt++;

			mcdr_reset_buffer(cdr);

			(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

			/* INFO_AUTHTOKEN submessage */
			rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy);

			ret = cdr_serialize_append_writer_edp(cdr, w, w_eid, r_eid, sn);
		}
	}

	if (ret) {
		(void)ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
						mcdr_buffer_length(cdr), loc,
						bw->backup_link_enabled);

		ptcp->send_edp_cnt++;

		pub_writer_send_heartbeat(ptcp_proxy, false, false);
	}

	return;
}

void sub_writer_on_acknack(const struct buildin_writer *bw,
			   struct participant_proxy  *ptcp_proxy,
			   const struct submessage_acknack *msg)
{
	const struct rtps_entity_id	*w_eid;
	const struct rtps_entity_id	*r_eid;

	struct buildin_reader_proxy	*proxy;
	struct participant		*ptcp;
	struct mvbs_cdr			*cdr;
	mvbs_reader_t			*r;
	locator_t			*loc;

	struct rtps_sn			sn;

	uint32_t	i = 0;
	int64_t		base_sn = 0;
	bool		ret = false;

	proxy = &ptcp_proxy->sddp_proxies.sub_writer;

	pr_debug("[%s] sub > ack msg: {%d, base: %d-%u, bits: %d, 0x%08X}; {%d, %d:%d}",
		ptcp_proxy_get_name(ptcp_proxy), msg->count,
		msg->reader_sn_state.base.high, msg->reader_sn_state.base.low,
		msg->reader_sn_state.num_bits, msg->reader_sn_state.bitmap[0],
		proxy->acknack_count, proxy->start_sn, proxy->avail_bits);

	/* Step1: Preemptive ACK Handle, reset related counter */
	if (msg_acknack_is_preemtive(msg)) {
		proxy->start_sn		= 1;
		proxy->avail_bits	= 0;
		proxy->acknack_count	= msg->count;

		sub_writer_send_heartbeat(ptcp_proxy, false, false);

		pr_info("[%s] sub reader send a preemptive ack, reset count",
					ptcp_proxy_get_name(ptcp_proxy));

		return;
	}

	/* Step2: Filter out invalid ACKNACK package */
	if (msg->count <= proxy->acknack_count) {
		pr_debug("%s: Recv ACK CNT: %d, Last ACK CNT: %d",
						bw->name, msg->count,
						proxy->acknack_count);
		return;
	}

	proxy->acknack_count = msg->count;

	/* Step3: Re-send out lost package. */
	w_eid = &bw->eid;
	r_eid = &bw->remote_eid;

	ptcp  = ptcp_proxy_get_ptcp(ptcp_proxy);
	cdr   = ptcp_get_tx_buffer(ptcp);

	pr_debug(" <<< %s: send EDP data to %s", bw->name, ptcp_proxy->ptcp_name);
#if 0
	rtps_sn_set_dump(&msg->reader_sn_state);
#endif

	base_sn = rtps_sn_to_int64(&msg->reader_sn_state.base);
	proxy->start_sn = (uint16_t)base_sn;
	loc	= ptcp_proxy_get_meta_uc_loc(ptcp_proxy);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	/* INFO_AUTHTOKEN submessage */
	rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy);

	for (i = 0; i < msg->reader_sn_state.num_bits; i++) {
		/* 0 bit indicate its related package has been received */
		if (!rtps_sn_set_is_valid(&msg->reader_sn_state, i)) {
			continue;
		}

		/* 1 bit indicate its related package has been lost */
		rtps_sn_set_value(&sn, base_sn + i);

		r = ptcp_get_reader_by_index(ptcp, (uint16_t)base_sn + i - 1);
		if (r == NULL) {
			pr_err(ERR_FAULT, "Fail to get reader of %d",
						(uint32_t)base_sn + i - 1);
			break;
		}

		pr_verb("SN: %d, TopicName: %s", (uint32_t)base_sn+i,
						reader_get_topicname(r));

		ret = cdr_serialize_append_reader_edp(cdr, r, w_eid, r_eid, sn);
		if (!ret) {
			(void)ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
						mcdr_buffer_length(cdr), loc,
						bw->backup_link_enabled);

			ptcp->send_edp_cnt++;

			mcdr_reset_buffer(cdr);

			(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

			/* INFO_AUTHTOKEN submessage */
			rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy);

			ret = cdr_serialize_append_reader_edp(cdr, r, w_eid,
							      r_eid, sn);
		}
	}

	if (ret) {
		(void)ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
						mcdr_buffer_length(cdr), loc,
						bw->backup_link_enabled);

		ptcp->send_edp_cnt++;

		sub_writer_send_heartbeat(ptcp_proxy, false, false);
	}

	return;
}

void pub_writer_send_heartbeat(struct participant_proxy *ptcp_proxy,
						bool final, bool initial)
{
	struct rtps_sn			first_sn;
	struct rtps_sn			last_sn;
	struct participant		*ptcp = NULL;
	struct mvbs_cdr			*cdr;
	const struct buildin_writer	*w;
	locator_t			*loc;
	struct buildin_reader_proxy	*proxy;
	uint8_t				max_writers;
	uint32_t			hb_count;
	int32_t				ret = 0;

	if (!ptcp_proxy_has_pub_reader(ptcp_proxy)) {
		return;
	}

	ptcp	    = ptcp_proxy_get_ptcp(ptcp_proxy);
	max_writers = ptcp_get_max_user_writers(ptcp);

	w	    = &dpde_writers[PUB_WRITER];
	proxy	= &ptcp_proxy->sddp_proxies.pub_writer;

	rtps_sn_set_value(&first_sn, 1);
	rtps_sn_set_value(&last_sn, (int64_t)max_writers);

	if (max_writers < proxy->start_sn) {
		if (ptcp_proxy->pub_writer_edp_completed == 0) {
			pr_info("%s: " GUID_PREFIX_FMT " received %d writers EDP",
				ptcp_proxy_get_name(ptcp_proxy),
				GUID_PREFIX_PARTS(ptcp_proxy->guid.prefix.id),
				max_writers);

			ptcp_proxy->pub_writer_edp_completed = 1;
		}
	}

	cdr	    = ptcp_get_tx_buffer(ptcp);
	loc	    = ptcp_proxy_get_meta_uc_loc(ptcp_proxy);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy)) {
		return;
	}

	hb_count = ptcp->pub_writer_hb_count;

	if (!initial) {
		ptcp->pub_writer_hb_count++;
	}

	(void)rtps_msg_add_submsg_heartbeat(cdr, &w->remote_eid, &w->eid,
					    first_sn, last_sn, hb_count,
					    final, false);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
				  mcdr_buffer_length(cdr),
				  loc, w->backup_link_enabled);

	ptcp->send_bi_hb_cnt++;

	pr_debug("%s: send heartbeat to %s", w->name,
					     ptcp_proxy_get_name(ptcp_proxy));

	if (ret != 0) {
		pr_warn("%s: Fail to send heartbeat to %s.", w->name,
							ptcp_proxy->ptcp_name);
	}
}

void sub_writer_send_heartbeat(struct participant_proxy *ptcp_proxy,
						bool final, bool initial)
{
	struct rtps_sn			first_sn;
	struct rtps_sn			last_sn;
	const struct buildin_writer	*w;
	struct mvbs_cdr			*cdr;
	locator_t			*loc;
	struct participant		*ptcp = NULL;
	struct buildin_reader_proxy	*proxy;
	uint8_t				max_readers;
	uint32_t			hb_count;
	int32_t				ret = 0;

	if (!ptcp_proxy_has_sub_reader(ptcp_proxy)) {
		return;
	}

	ptcp	    = ptcp_proxy_get_ptcp(ptcp_proxy);
	max_readers = ptcp_get_max_user_readers(ptcp);

	w	    = &dpde_writers[SUB_WRITER];
	proxy	= &ptcp_proxy->sddp_proxies.sub_writer;

	rtps_sn_set_value(&first_sn, 1);
	rtps_sn_set_value(&last_sn, (int64_t)max_readers);

	if (max_readers < proxy->start_sn) {
		if (ptcp_proxy->sub_writer_edp_completed == 0) {
			pr_info("%s: " GUID_PREFIX_FMT " received %d readers EDP",
				ptcp_proxy_get_name(ptcp_proxy),
				GUID_PREFIX_PARTS(ptcp_proxy->guid.prefix.id),
				max_readers);

			ptcp_proxy->sub_writer_edp_completed = 1;
		}
	}

	cdr	    = ptcp_get_tx_buffer(ptcp);
	loc	    = ptcp_proxy_get_meta_uc_loc(ptcp_proxy);
	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy)) {
		return;
	}

	hb_count = ptcp->sub_writer_hb_count;

	if (!initial) {
		ptcp->sub_writer_hb_count++;
	}

	(void)rtps_msg_add_submsg_heartbeat(cdr, &w->remote_eid, &w->eid,
					    first_sn, last_sn, hb_count,
					    final, false);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
				  mcdr_buffer_length(cdr),
				  loc, w->backup_link_enabled);

	ptcp->send_bi_hb_cnt++;

	pr_debug("%s: send heartbeat to %s", w->name, ptcp_proxy->ptcp_name);

	if (ret != 0) {
		pr_warn("%s: Fail to send heartbeat to %s.", w->name,
							ptcp_proxy->ptcp_name);
	}
}

#if 0
static void sddp_writer_send_gap(const struct buildin_writer *w,
				 const struct participant_proxy *ptcp_proxy)
{
	(void)w;
	(void)ptcp_proxy;
}
#endif

/*
 * sample_cnt:
 * 0x0000: Send preemptive ACK
 * 0xFFFF: Request all package
 * ......:
 */
void pub_reader_send_acknack(struct participant_proxy  *ptcp_proxy,
						uint16_t sample_cnt)
{
	const struct buildin_reader	*r;
	struct rtps_sn_set		set = { { 0 }, 0, { 0 } };
	struct participant		*ptcp  = NULL;
	struct mvbs_cdr			*cdr   = NULL;
	struct buildin_writer_proxy	*proxy = NULL;
	locator_t			*loc   = NULL;

	int32_t		ret;
	uint16_t	count;

	if (!ptcp_proxy_has_pub_writer(ptcp_proxy)) {
		return;
	}

	loc	= ptcp_proxy_get_meta_uc_loc(ptcp_proxy);
	r	= &dpde_readers[PUB_READER];
	proxy	= &ptcp_proxy->sddp_proxies.pub_reader;

	if (sample_cnt == 0) {
		rtps_sn_set_value(&set.base, 0);

		set.num_bits = 0;

		pr_debug("[%s] send preemptive acknack to [%s]", r->name,
							ptcp_proxy->ptcp_name);
	} else {
		count = buildin_writer_proxy_to_sn_set(proxy, &set, sample_cnt);

		pr_debug("[%s] request %d samples from [%s]", r->name, count,
							ptcp_proxy->ptcp_name);
		if (count == 0) {
			return;
		}
	}

	ptcp = ptcp_proxy_get_ptcp(ptcp_proxy);
	cdr  = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy)) {
		return;
	}

	(void)rtps_msg_add_submsg_acknack(cdr, &r->remote_eid, &r->eid, &set,
					       proxy->acknack_count, false);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
				  mcdr_buffer_length(cdr), loc,
				  r->backup_link_enabled);

	ptcp->send_bi_ack_cnt++;

	if (ret < 0) {
		pr_warn("transport send acknack failed (%d)", ret);
	} else {
		proxy->acknack_count++;
	}
}

void sub_reader_send_acknack(struct participant_proxy  *ptcp_proxy,
						uint16_t sample_cnt)
{
	const struct buildin_reader	*r;
	struct rtps_sn_set		set;
	struct participant		*ptcp  = NULL;
	struct mvbs_cdr			*cdr   = NULL;
	struct buildin_writer_proxy	*proxy = NULL;
	locator_t			*loc   = NULL;

	int32_t		ret;
	uint16_t	count;

	if (!ptcp_proxy_has_sub_writer(ptcp_proxy)) {
		return;
	}

	loc	= ptcp_proxy_get_meta_uc_loc(ptcp_proxy);
	r	= &dpde_readers[SUB_READER];
	proxy	= &ptcp_proxy->sddp_proxies.sub_reader;

	if (sample_cnt == 0) {
		rtps_sn_set_value(&set.base, 0);

		set.num_bits = 0;

		pr_debug("[%s] send preemptive acknack to [%s]", r->name,
							ptcp_proxy->ptcp_name);
	} else {
		count = buildin_writer_proxy_to_sn_set(proxy, &set, sample_cnt);

		pr_debug("[%s] request %d samples from [%s]", r->name, count,
							ptcp_proxy->ptcp_name);
		if (count == 0) {
			return;
		}
	}

	ptcp = ptcp_proxy_get_ptcp(ptcp_proxy);
	cdr  = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy)) {
		return;
	}

	(void)rtps_msg_add_submsg_acknack(cdr, &r->remote_eid, &r->eid, &set,
					       proxy->acknack_count, false);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
				  mcdr_buffer_length(cdr), loc,
				  r->backup_link_enabled);

	ptcp->send_bi_ack_cnt++;

	if (ret < 0) {
		pr_warn("transport send acknack failed(%d)", ret);
	} else {
		proxy->acknack_count++;
	}
}

void sub_reader_send_ack(struct participant_proxy *ptcp_proxy,
			 int64_t proxy_start_sn)
{
	const struct buildin_reader	*r;
	struct rtps_sn_set		set;
	struct participant		*ptcp  = NULL;
	struct mvbs_cdr			*cdr   = NULL;
	struct buildin_writer_proxy	*proxy = NULL;
	locator_t			*loc   = NULL;

	int32_t		ret;

	if (!ptcp_proxy_has_sub_writer(ptcp_proxy)) {
		return;
	}

	loc	= ptcp_proxy_get_meta_uc_loc(ptcp_proxy);
	r	= &dpde_readers[SUB_READER];
	proxy	= &ptcp_proxy->sddp_proxies.sub_reader;

	rtps_sn_set_value(&set.base, proxy_start_sn);

	set.num_bits = 0;

	ptcp = ptcp_proxy_get_ptcp(ptcp_proxy);
	cdr  = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy)) {
		return;
	}

	(void)rtps_msg_add_submsg_acknack(cdr, &r->remote_eid, &r->eid, &set,
					       proxy->acknack_count, false);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
				  mcdr_buffer_length(cdr), loc,
				  r->backup_link_enabled);

	ptcp->send_bi_ack_cnt++;

	if (ret < 0) {
		pr_err(ret, "transport send acknack failed(%d)", ret);
	} else {
		proxy->acknack_count++;
	}
}

void pub_reader_send_ack(struct participant_proxy *ptcp_proxy, int64_t proxy_start_sn)
{
	const struct buildin_reader	*r;
	struct rtps_sn_set		set;
	struct participant		*ptcp  = NULL;
	struct mvbs_cdr			*cdr   = NULL;
	struct buildin_writer_proxy	*proxy = NULL;
	locator_t			*loc   = NULL;

	int32_t		ret;

	if (!ptcp_proxy_has_pub_writer(ptcp_proxy)) {
		return;
	}

	loc	= ptcp_proxy_get_meta_uc_loc(ptcp_proxy);
	r	= &dpde_readers[PUB_READER];
	proxy	= &ptcp_proxy->sddp_proxies.pub_reader;

	rtps_sn_set_value(&set.base, proxy_start_sn);

	set.num_bits = 0;

	ptcp = ptcp_proxy_get_ptcp(ptcp_proxy);
	cdr  = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy)) {
		return;
	}

	(void)rtps_msg_add_submsg_acknack(cdr, &r->remote_eid, &r->eid, &set,
					       proxy->acknack_count, false);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
				  mcdr_buffer_length(cdr), loc,
				  r->backup_link_enabled);

	ptcp->send_bi_ack_cnt++;

	if (ret < 0) {
		pr_err(ret, "transport send acknack failed(%d)", ret);
	} else {
		proxy->acknack_count++;
	}
}

void pub_writer_send_gap(const struct participant_proxy *ptcp_proxy,
			 struct rtps_sn *gap_start, struct rtps_sn_set *gap_list)
{
	struct mvbs_cdr			*cdr = NULL;
	locator_t			*loc = NULL;
	struct participant		*ptcp = NULL;
	const struct buildin_writer	*w = NULL;
	int32_t				ret = 0;

	w = &dpde_writers[PUB_WRITER];

	ptcp = ptcp_proxy_get_ptcp(ptcp_proxy);

	loc = ptcp_proxy_get_user_uc_loc(ptcp_proxy);

	cdr = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy)) {
		return;
	}

	(void)rtps_msg_add_submsg_gap(cdr, &w->eid, &w->remote_eid, *gap_start, gap_list);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr), mcdr_buffer_length(cdr),
				  loc, w->backup_link_enabled);

	ptcp->send_bi_gap_cnt++;

	if (ret != 0) {
		pr_err(ret, "Fail to send submessage gap.");
	}
}

void sub_writer_send_gap(const struct participant_proxy *ptcp_proxy,
			 struct rtps_sn *gap_start, struct rtps_sn_set *gap_list)
{
	struct mvbs_cdr			*cdr = NULL;
	locator_t			*loc = NULL;
	struct participant		*ptcp = NULL;
	const struct buildin_writer	*w = NULL;
	int32_t				ret = 0;

	w = &dpde_writers[SUB_WRITER];

	ptcp = ptcp_proxy_get_ptcp(ptcp_proxy);

	loc = ptcp_proxy_get_user_uc_loc(ptcp_proxy);

	cdr = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, ptcp_proxy)) {
		return;
	}

	(void)rtps_msg_add_submsg_gap(cdr, &w->eid, &w->remote_eid, *gap_start, gap_list);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr), mcdr_buffer_length(cdr),
				  loc, w->backup_link_enabled);

	ptcp->send_bi_gap_cnt++;

	if (ret != 0) {
		pr_err(ret, "Fail to send submessage gap.");
	}
}

void pub_writer_on_ptcp_online(const struct buildin_writer *w,
				struct participant *ptcp,
				struct participant_proxy *ptcp_proxy)
{
	(void)w;
	(void)ptcp;

	if (!ptcp_proxy_has_pub_reader(ptcp_proxy)) {
		return;
	}

	buildin_reader_proxy_init(&ptcp_proxy->sddp_proxies.pub_writer);

#if 0
	pr_debug("%s: send all writer edp to %s", w->name, ptcp_proxy->ptcp_name);

	sddp_pub_all_publisher(ptcp, ptcp_proxy_get_meta_uc_loc(ptcp_proxy),
						w->backup_link_enabled);
#endif
	pub_writer_send_heartbeat(ptcp_proxy, false, true);

	return;
}

void sub_writer_on_ptcp_online(const struct buildin_writer *w,
				      struct participant *ptcp,
				      struct participant_proxy *ptcp_proxy)
{
	(void)w;
	(void)ptcp;

	if (!ptcp_proxy_has_sub_reader(ptcp_proxy)) {
		return;
	}

	buildin_reader_proxy_init(&ptcp_proxy->sddp_proxies.sub_writer);

#if 0
	pr_debug("%s: send all reader edp to %s", w->name, ptcp_proxy->ptcp_name);

	sddp_pub_all_subscriber(ptcp, ptcp_proxy_get_meta_uc_loc(ptcp_proxy),
						w->backup_link_enabled);
#endif
	sub_writer_send_heartbeat(ptcp_proxy, false, true);

	return;
}

void pub_reader_on_ptcp_online(const struct buildin_reader *r,
				      struct participant *ptcp,
				      struct participant_proxy *ptcp_proxy)
{
	(void)r;
	(void)ptcp;

	if (!ptcp_proxy_has_pub_writer(ptcp_proxy)) {
		return;
	}

	buildin_writer_proxy_init(&ptcp_proxy->sddp_proxies.pub_reader);

	/*
	 * Note: The primitive ACK is used to inform the peer that MVBS has rebooted.
	 */

	pub_reader_send_acknack(ptcp_proxy, 0);

	return;
}

void sub_reader_on_ptcp_online(const struct buildin_reader *r,
				      struct participant *ptcp,
				      struct participant_proxy *ptcp_proxy)
{
	(void)r;
	(void)ptcp;

	if (!ptcp_proxy_has_sub_writer(ptcp_proxy)) {
		return;
	}

	buildin_writer_proxy_init(&ptcp_proxy->sddp_proxies.sub_reader);

	/*
	 * Note: The primitive ACK is used to inform the peer that MVBS has rebooted.
	 */

	sub_reader_send_acknack(ptcp_proxy, 0);

	return;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
