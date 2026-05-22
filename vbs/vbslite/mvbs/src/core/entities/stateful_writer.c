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

#define MVBSLOG_MODULE MVBSLOG_MODULE_WRITER

#include <core/core.h>
#include <mvbs/errno.h>
#include <mvbs/utils/time.h>
#include <mvbs/utils/timer.h>
#include <mvbs/utils/string.h>
#include <mvbs/utils/log.h>
#include <mcdr/mcdr.h>
#include <messages/message_factory.h>

#if SFW_VERBOSE || RTPS_GLOBAL_VERBOSE
#undef MVBSLOG_LEVEL
#define MVBSLOG_LEVEL MVBSLOG_VERB
#endif

static void sfwriter_check_change_ack_status(mvbs_writer_t *w)
{
	/*
	 * For NOT VOLATILE (TRANSIENT_LOCAL) writer:
	 * Implement deferred cache change reclamation strategy to retain
	 * historical samples for late-joining readers.
	 */
	if (writer_get_durability_kind(w) != (uint16_t)VOLATILE) {
		return;
	}

	/*
	 * For VOLATILE writer:
	 * Proactively purge acknowledged samples to free up cache resources
	 * for new data storage.
	 */
	writer_cache_clean_all_acked(w);
}

static bool sfwriter_on_preempt_acknack(mvbs_writer_t *w,
					struct reader_proxy *rproxy,
					const struct submessage_acknack *msg)
{
	const struct rtps_sn_set *sn_set = &msg->reader_sn_state;

	/* Return if it isn't a preempt acknack */
	if ((!rtps_sn_equal_zero(&sn_set->base)) || (sn_set->num_bits != 0)) {
		return false;
	}

	rproxy->acknack_count = msg->count;

	if(rproxy->durability_kind == (uint8_t)TRANSIENT_LOCAL) {
		/* send the whole history cache to remote reader */
		writer_send_history(w, rproxy);

		pr_verb("Preempt acknack. Send whole history to reader: %s",
				ptcp_proxy_get_name(rproxy->ptcp_proxy));

		return true;
	}

	if(rproxy->durability_kind == (uint8_t)VOLATILE) {
		/* send a heartbeat(fistSN > lastSN) to remote reader */
		sfwriter_send_pree_heartbeat(w, rproxy);

		return true;
	}

	return true;

}

void sfwriter_on_new_acknack(mvbs_writer_t *w,
			     const struct submessage_acknack *msg,
			     const struct participant_proxy  *ptcp_proxy)
{
	struct reader_proxy		*rproxy = NULL;
	struct writer_cache_change	*wcc = NULL;
	struct rtps_gap_set		gap = { { 0 }, { { 0 }, 0, { 0 } } };
	struct rtps_sn			sn = { 0 };
	struct rtps_sn			next_send = { 0 };
	bool				ret	= false;

	if ((w == NULL) || (msg == NULL) || (ptcp_proxy == NULL)) {
		pr_err(ERR_INVALID, "Writer or msg or ptcp_proxy is NULL");
		return;
	}

	rproxy = writer_get_proxy(w, ptcp_proxy, msg->reader_id);
	if (rproxy == NULL) {
		pr_debug("Drop acknack from "ENTITY_ID_FMT" with in ptcp: %s",
					ENTITY_ID_PARTS(msg->reader_id),
					ptcp_proxy_get_name(ptcp_proxy));
		return;
	}

	if (sfwriter_on_preempt_acknack(w, rproxy, msg)) {
		pr_verb("Preempt acknack received. Resending history or pree heartbeat.");
		return;
	}

	if (msg->count <= rproxy->acknack_count) {
		pr_debug("ACK Count too small. Dropping acknack.");
		return;
	}

	rproxy->acknack_count = msg->count;

	/*
	 * Get the next-send sequence number of writer.
	 * If base > next-send (next_send = max_sent + 1),
	 * the ACK is considered invalid.
	 */
	next_send = writer_get_next_send_sn(w);
	if (rtps_sn_less(&next_send, &msg->reader_sn_state.base)) {
		pr_debug("acknack's base greater than next-send SN of writer.");
		return;
	}

	/* ACK message:      |-----------------|
	 *         Base SN-->|<-- num_bits  -->|
	 *
	 * RTPS 2.5 section 8.3.8.1.5
	 *
	 * The Reader sends the AckNack message to the Writer to communicate its
	 * state with respect to the sequence numbers used by the Writer.
	 *
	 * The message serves two purposes simultaneously:
	 * - The Submessage acknowledges all sequence numbers up to and
	 *   including the one just before the lowest sequence number in the
	 *   SequenceNumberSet (that is readerSNState.base -1).
	 * - The Submessage negatively-acknowledges (requests) the sequence
	 *   numbers that appear explicitly in the set. The mechanism to
	 *   explicitly represent sequence numbers depends on the PSM.
	 *   Typically, a compact representation (such as a bitmap) is used.
	 */

	/*
	 * There are two purposes in the message:
	 * 1) ack:  The writer should update the confirmation status of internal
	 *          cache changes based on this information.
	 * 2) nack: The writer needs to either resend the missing data or send
	 *          gap packets to notify reader source data missing.
	 */

	/*
	 * For a reader_proxy:
	 *
	 *  --- ACKED SN --> | <--- UNACKED SN -----
	 *                   | changes_lowmark
	 */

	/* === 1) positive ack === */

	/* acknack.base_sn > rproxy.changes_lowmark */
	if (!rtps_sn_lessequal(&msg->reader_sn_state.base,
			       &rproxy->changes_lowmark)) {
		/* acknowledges the SN (..., acknack.base_sn -1] */
		reader_proxy_acked_changes_set(rproxy, &msg->reader_sn_state.base);

		/*
		 * Try to reclaim cache change resource in the history after
		 * some cache ack state have been update.
		 */
		sfwriter_check_change_ack_status(w);
	}

	/* Only positive ack */
	if (msg->reader_sn_state.num_bits == 0) {
		return;
	}

	/* === 2) negative ack === */

	/*
	 * Prepare the gap_set:
	 *
	 * RTPS spec v2.5 - section 8.3.8.4.5 :
	 * The set of sequence numbers that identify the corresponding changes
	 * appear in the gap message divided in two groups:
	 * 1. All sequence numbers in the range:
	 *    gapstart <= sequence_number <= gaplist.base -1
	 * 2. All the sequence numbers that appear explicitly listed in the
	 *    gaplist, that is, both groups of sequence numbers are marked as
	 *    "irrelevant" and do not need to be requested again by the receiver.
	 */
	mvbs_memzero(&gap, sizeof(gap));

	sn = msg->reader_sn_state.base;

	/* check each bit in the nack bitmap */
	for (uint32_t i = 0; i < msg->reader_sn_state.num_bits; i++) {
		wcc = writer_cache_get_cc(w, sn);

		rtps_sn_increase(&sn);

		/*
		 * Test the bit: Range [base, base + numbits - 1]
		 * 1: The sample of base_sn + i has been acked
		 * 0: The sample of base_sn + i should be resent
		 */
		if (!rtps_sn_set_is_valid(&msg->reader_sn_state, i)) {
			writer_cache_mark_acked(wcc, rproxy);

			continue;
		}

		if (wcc != NULL) {
			/* 1) resend requested changes */
			ret = writer_send_data_to(w, wcc, rproxy);

			pr_verb("send packet on acknack seq:{%d.%u}.",
						sn.high, sn.low);

			if (ret) {
				writer_resend_samples_increase(w);
				/* 2) update the cache change status */
				(void)cache_change_update_trans_status(wcc,
					(uint16_t)TRANS_CODE_PART_FAIL_HAS_BEEN_RESENT);
			}
		} else {
			/* 3) Send gap message to indicate the package is lost. */
			if (gap.gap_list.num_bits == 0) {
				gap.gap_start     = sn;
				gap.gap_list.base = rtps_sn_add_value(&sn, 1);
			} else {
				rtps_sn_set_add(&gap.gap_list, &sn);
			}
		}
	}

	/* send the gap msg */
	if (!rtps_sn_equal_zero(&gap.gap_start)) {
		sfwriter_send_gap(w, rproxy, gap.gap_start, &gap.gap_list);
	}
}

void sfwriter_send_gap(mvbs_writer_t *w, struct reader_proxy *rproxy,
		       struct rtps_sn gap_start, struct rtps_sn_set *gap_list)
{
	struct mvbs_cdr		*cdr;
	locator_t		*loc = NULL;
	struct participant	*ptcp = NULL;
	struct rtps_entity_id	eid;
	int32_t ret		= 0;

	if (w == NULL) {
		pr_err(ERR_INVALID, "Writer is NULL.");
		return;
	}

	loc = ptcp_proxy_get_user_uc_loc(rproxy->ptcp_proxy);

	ptcp = writer_get_ptcp(w);

	cdr = ptcp_get_tx_buffer(ptcp);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, rproxy->ptcp_proxy)) {
		return;
	}

	eid = writer_get_eid(w);

	(void)rtps_msg_add_submsg_gap(cdr, &eid, reader_proxy_get_eid(rproxy),
				      gap_start, gap_list);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
				  mcdr_buffer_length(cdr), loc,
				  w->backup_enabled);

	ptcp->send_user_gap_cnt++;

	if (ret != 0) {
		pr_err(ret, "Fail to send submessage gap.");
	} else {
		pr_verb("writer %s to %s, gap_start: {%d:%u}, gap_base:{%d:%u}",
			writer_get_topicname(w),
			rproxy->ptcp_proxy->ptcp_name,
			gap_start.high, gap_start.low,
			gap_list->base.high, gap_list->base.low);
	}
}

static void sfwriter_add_gaps_for_holes_in_history(mvbs_writer_t *w)
{
	struct reader_proxy *proxy;

	struct rtps_sn firstSeq = hc_get_min_seq(writer_get_history_cache(w));
	struct rtps_sn lastSeq  = hc_get_max_seq(writer_get_history_cache(w));
	struct rtps_sn subSeq	= rtps_sn_sub(&lastSeq, &firstSeq);

	/* If the history cache is empty, return */
	if (rtps_sn_equal(&firstSeq, &RTPS_SN_UNKNOWN)) {
		return;
	}

	/*
	 * If the sample's SN in the history cache is contiguous and unbroken,
	 * return.
	 * [firstSeq, lastSeq]
	 */
	if ((subSeq.low + 1U) == hc_get_cur_count(writer_get_history_cache(w))) {
		return;
	}

	pr_debug("{%d:%d} --> {%d:%d} history cache count:%d",
				firstSeq.high, firstSeq.low,
				lastSeq.high, lastSeq.low,
				hc_get_cur_count(writer_get_history_cache(w)));

	/* There are holes in the history. */

	struct cache_change	*cc;
	struct rtps_sn		gapStart = firstSeq;
	struct rtps_sn		gapBase  = firstSeq;
	struct rtps_sn_set	gapList;

	rtps_sn_set_init(&gapList, &gapBase);

	mvbs_list_for_each_entry(cc, &writer_get_history_cache(w)->caches,
							history_node) {
		rtps_sn_set_add(&gapList, &cc->sn);
	}

	gapList.num_bits = subSeq.low + 1U;

	rtps_sn_set_invert_bitmap(&gapList);

	/*coverity[misra_c_2012_rule_15_6_violation:SUPPRESS]*/
	writer_foreach_proxy(w, proxy) {
		sfwriter_send_gap(w, proxy, gapStart, &gapList);
	}

	return;
}

void sfwriter_send_heartbeat(mvbs_writer_t *w, bool final)
{
	struct rtps_sn		firstSN;
	struct rtps_sn		lastSN;
	struct reader_proxy	*proxy;
	struct mvbs_cdr	*cdr;
	locator_t		*loc;
	struct participant	*ptcp = NULL;
	struct rtps_entity_id	eid;
	int32_t	ret = 0;

	if (w == NULL) {
		pr_err(ERR_INVALID, "Writer is NULL.");
		return;
	}

	ptcp = writer_get_ptcp(w);

	if (writer_has_no_online_proxy(w)) {
		pr_verb("Skipping heartbeat. No proxies.");
		return;
	}

	sfwriter_add_gaps_for_holes_in_history(w);

	firstSN = hc_get_min_seq(writer_get_history_cache(w));
	lastSN  = hc_get_max_seq(writer_get_history_cache(w));

	/* if history is empty, fisrtsn is next_to_send, lastsn is fisrtsn -1 */
	if (rtps_sn_equal(&firstSN, &RTPS_SN_UNKNOWN) ||
	    rtps_sn_equal(&lastSN, &RTPS_SN_UNKNOWN)) {
		firstSN = writer_get_next_send_sn(w);
		lastSN  = rtps_sn_sub_value(&firstSN, 1U);
	}

	cdr = ptcp_get_tx_buffer(ptcp);

	/*coverity[misra_c_2012_rule_15_6_violation:SUPPRESS]*/
	writer_foreach_proxy(w, proxy) {
		if (!reader_proxy_is_reliable(proxy)) {
			continue;
		}

		loc = ptcp_proxy_get_user_uc_loc(proxy->ptcp_proxy);

		mcdr_reset_buffer(cdr);

		(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

		if (!rtps_msg_add_info_authtoken(cdr, ptcp, proxy->ptcp_proxy)) {
			return;
		}

		eid = writer_get_eid(w);

		(void)rtps_msg_add_submsg_heartbeat(cdr, reader_proxy_get_eid(proxy),
					&eid, firstSN, lastSN,
					writer_hb_count(w), final, false);

		ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
					  mcdr_buffer_length(cdr),
					  loc, w->backup_enabled);

		ptcp->send_user_hb_cnt++;

		if (ret < 0) {
			/* send heartbeat failed, set period to next 5ms*/
			uint64_t ns = TIME_NSEC_PER_MSEC;

			ns = ns * 5U;

			(void)mvbs_timer_update_timeout(ptcp,
				writer_get_rt_data(w)->heartbeat_td,
				MVBS_TIMER_RELTIME, 0, (uint32_t)ns);
		} else {
			if ((writer_e2e_has_enabled(w)) && (!writer_is_periodic(w))) {
				const mvbs_duration_t *duration_hb;

				duration_hb   = writer_liveliness_announce_period(w);

				(void)mvbs_timer_update_timeout(ptcp,
						writer_get_rt_data(w)->heartbeat_td,
						MVBS_TIMER_RELTIME,
						duration_hb->seconds, duration_hb->nanosec);

			} else {
				const struct heartbeat_policy *time_hb = writer_get_hb_policy(w);

				uint32_t nsec = (uint32_t)((time_hb->period_msec * (uint32_t)TIME_NSEC_PER_MSEC));

				(void)mvbs_timer_update_timeout(ptcp,
					writer_get_rt_data(w)->heartbeat_td,
					MVBS_TIMER_RELTIME,
					time_hb->period_sec, nsec);
			}
		}
	}

	if (ret >= 0) {
		writer_hb_count_increase(w);
	}
}

void sfwriter_send_pree_heartbeat(mvbs_writer_t *w, struct reader_proxy	*proxy)
{
	struct rtps_sn		firstSN;
	struct rtps_sn		lastSN;
	struct mvbs_cdr		*cdr;
	locator_t		*loc;
	struct participant	*ptcp = NULL;
	struct rtps_entity_id	eid;

	int32_t	ret = 0;

	if (w == NULL) {
		pr_err(ERR_INVALID, "Writer is NULL.");
		return;
	}

	ptcp = writer_get_ptcp(w);

	if (hc_is_empty(writer_get_history_cache(w))) {
		firstSN = writer_get_next_send_sn(w);
		lastSN = rtps_sn_sub_value(&firstSN, 1U);
	} else {
		lastSN = hc_get_max_seq(writer_get_history_cache(w));
		firstSN = rtps_sn_add_value(&lastSN, 1U);
	}

	cdr = ptcp_get_tx_buffer(ptcp);

	loc = ptcp_proxy_get_user_uc_loc(proxy->ptcp_proxy);

	mcdr_reset_buffer(cdr);

	(void)rtps_msg_add_header(cdr, &ptcp->guid_prefix);

	if (!rtps_msg_add_info_authtoken(cdr, ptcp, proxy->ptcp_proxy)) {
		return;
	}

	eid = writer_get_eid(w);

	(void)rtps_msg_add_submsg_heartbeat(cdr, reader_proxy_get_eid(proxy),
				&eid, firstSN, lastSN,
				writer_hb_count(w), false, false);

	ret = ptcp_send_buffer_to(ptcp, mcdr_get_buffer(cdr),
					mcdr_buffer_length(cdr),
					loc,
					w->backup_enabled);

	ptcp->send_user_hb_cnt++;

	if (ret >= 0) {
		writer_hb_count_increase(w);
	}
}

static void sfwriter_send_heartbeat_loop(mvbs_writer_t *w)
{
	sfwriter_send_heartbeat(w, false);
	writer_send_samples_reset(w);
}

static void sfwriter_heartbeat_jumppad(void *sfw)
{
	mvbs_writer_t *w = (mvbs_writer_t *)(sfw);

	sfwriter_send_heartbeat_loop(w);
}

static void writer_liveliness_timer_handler_by_e2e(void *sfw)
{
	mvbs_writer_t *w = (mvbs_writer_t *)(sfw);

	wlp_writer_assert_liveliness(w, true);
}

int32_t sfwriter_init(mvbs_writer_t *w)
{
	int32_t ret;
	struct participant *ptcp = NULL;

	if (w == NULL) {
		pr_err(ERR_INVALID, "Writer is NULL.");
		return -ERR_INVALID;
	}

	ptcp = writer_get_ptcp(w);
	if (ptcp == NULL) {
		pr_err(ERR_INVALID, "Fail to get ptcp by writer of [%s].",
						writer_get_topicname(w));
		return -ERR_INVALID;
	}

	if (!writer_is_stateful(w)) {
		return 0;
	}

	if ((writer_e2e_has_enabled(w)) && (!writer_is_periodic(w))) {
		const mvbs_duration_t *duration_hb;

		duration_hb = writer_liveliness_announce_period(w);

		writer_get_rt_data(w)->heartbeat_td = mvbs_timer_create(ptcp,
				writer_liveliness_timer_handler_by_e2e,
				(void *)w, 0);

		if (writer_get_rt_data(w)->heartbeat_td == TIMER_DESC_INVALID) {
			pr_err(ERR_NOMEM, "Fail to create heartbeat_td timer for writer[%s]", writer_get_topicname(w));
			return -ERR_NOMEM;
		}

		ret = mvbs_timer_start(ptcp, writer_get_rt_data(w)->heartbeat_td,
					MVBS_TIMER_RELTIME,
					duration_hb->seconds,
					duration_hb->nanosec);
		if (ret < 0) {
			pr_err(ret, "Fail to start liveliness timer for writer[%s]", writer_get_topicname(w));
			mvbs_timer_delete(ptcp, writer_get_rt_data(w)->heartbeat_td);
			return ret;
		}
	} else {
		const struct heartbeat_policy *hb_policy = writer_get_hb_policy(w);
		uint32_t nsec = (uint32_t)((hb_policy->period_msec * (uint32_t)TIME_NSEC_PER_MSEC));

		writer_get_rt_data(w)->heartbeat_td = mvbs_timer_create(ptcp,
						sfwriter_heartbeat_jumppad,
						(void *)w, 1);
		if (writer_get_rt_data(w)->heartbeat_td == TIMER_DESC_INVALID) {
			pr_err(ERR_NOMEM, "Fail to create heartbeat_td timer for writer[%s]", writer_get_topicname(w));
			return -ERR_NOMEM;
		}

		ret = mvbs_timer_start(ptcp, writer_get_rt_data(w)->heartbeat_td,
				       MVBS_TIMER_RELTIME, hb_policy->period_sec, nsec);
		if (ret < 0) {
			pr_err(ret, "Fail to start liveliness timer for writer[%s]", writer_get_topicname(w));
			mvbs_timer_delete(ptcp, writer_get_rt_data(w)->heartbeat_td);
			return ret;
		}
	}

	writer_hb_count_reset(w);
	writer_get_rt_data(w)->running  = true;

	return 0;
}

void sfwriter_deinit(mvbs_writer_t *w)
{
	struct participant *ptcp;

	if (w == NULL) {
		pr_err(ERR_INVALID, "Writer is NULL.");
		return;
	}

	ptcp = writer_get_ptcp(w);

	mvbs_timer_delete(ptcp, writer_get_rt_data(w)->heartbeat_td);
}

#undef SFW_VERBOSE

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
