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

#define MVBSLOG_MODULE MVBSLOG_MODULE_READER_PROXY

#include <core/core.h>
#include <mvbs/errno.h>
#include <mvbs/utils/log.h>
#include <mvbs/rtps/sequence_number.h>

#if READER_PROXY_VERBOSE || RTPS_GLOBAL_VERBOSE
#undef MVBSLOG_LEVEL
#define MVBSLOG_LEVEL MVBSLOG_VERB
#endif

void reader_proxy_update_lowmark(struct reader_proxy *rproxy,
				 const struct rtps_sn *seq_num)
{
	if ((rproxy == NULL) || (seq_num == NULL)) {
		pr_err(ERR_INVALID, "Invalid parameter.");
		return;
	}

	if (!reader_proxy_is_reliable(rproxy)) {
		return;
	}

	rproxy->changes_lowmark = *seq_num;
}

void reader_proxy_acked_changes_set(struct reader_proxy *rproxy,
				    const struct rtps_sn *base)
{
	mvbs_writer_t			*w = NULL;
	struct writer_cache_change	*wcc = NULL;
	struct rtps_sn			sn = { 0 };

	if ((rproxy == NULL) || (base == NULL)) {
		pr_err(ERR_INVALID, "Invalid parameter.");
		return;
	}

	if (!reader_proxy_is_reliable(rproxy)) {
		return;
	}

	/*
	 * Update the 'remote_readers' status information in wcc
	 * that less than 'base'
	 */
	w = reader_proxy_get_writer(rproxy);

	sn = hc_get_min_seq(writer_get_history_cache(w));

	/*
	 * It means there isn't any samples in the history that sn equal
	 * RTPS_SN_UNKNOWN.
	 */
	if (rtps_sn_equal(&sn, &RTPS_SN_UNKNOWN)) {
		return;
	}

	while (rtps_sn_less(&sn, base)) {
		wcc = writer_cache_get_cc(w, sn);

		writer_cache_mark_acked(wcc, rproxy);

		rtps_sn_increase(&sn);
	}

	/* Store the minimal UNACKED sample SN into changes_lowmark. */
	if (!rtps_sn_less(&rproxy->changes_lowmark, base)) {
		return;
	}

	rproxy->changes_lowmark = *base;

	pr_verb("new changes_lowmark for reader proxy is { %d.%u }.",
		rproxy->changes_lowmark.high, rproxy->changes_lowmark.low);
}

void reader_proxy_mark_all_cc_acked(struct reader_proxy *rproxy)
{
	struct writer_cache_change *wcc = NULL;
	struct cache_change *cc = NULL, *tmp = NULL;
	mvbs_writer_t *w = NULL;

	if (rproxy == NULL) {
		return;
	}

	w = reader_proxy_get_writer(rproxy);
	if (w == NULL || !writer_is_stateful(w)) {
		return;
	}

	mvbs_list_for_each_entry_safe(cc, tmp,
			&writer_get_history_cache(w)->caches, history_node) {
		wcc = to_writer_cache_change(cc);

		writer_cache_mark_acked(wcc, rproxy);
	}
}

void reader_proxy_init(struct reader_proxy *rproxy,
		       struct participant_proxy *ptcp_proxy,
		       const struct rtps_entity_id eid,
		       bool reliable,
		       uint8_t durability_kind)
{
	if (rproxy == NULL) {
		pr_err(ERR_INVALID, "proxy is null.");
		return;
	}

	/* Note: SHOULDN'T clean all the members in rproxy, for proxy->meta
	 * shouldn't be changed.
	 *
	 * mvbs_memzero(rproxy, sizeof(*rproxy));
	 */

	rproxy->ptcp_proxy		= ptcp_proxy;
	rproxy->eid			= eid;

	rproxy->acknack_count		= 0;

	rproxy->durability_kind		= durability_kind;

	rproxy->flags.reliable		= (reliable ? 1U : 0U);

	/* Not used now */
	rproxy->flags.use_multicast	= 0;
	rproxy->flags.suppress_unicast	= 0;
	rproxy->flags.unknown_eid	= 0;

	rtps_sn_set_value(&rproxy->changes_lowmark, 1);
}

void reader_proxy_free(struct reader_proxy *rproxy)
{
	mvbs_writer_t *w;

	w = rproxy->meta;

	rproxy->ptcp_proxy		= NULL;

	rproxy->meta			= w->data->proxy_free_list;
	w->data->proxy_free_list	= rproxy;

	w->data->proxy_active_cnt--;
}

struct reader_proxy *reader_proxy_alloc(mvbs_writer_t *w)
{
	struct reader_proxy *proxy;

	proxy = w->data->proxy_free_list;

	if (proxy != NULL) {
		w->data->proxy_active_cnt++;

		w->data->proxy_free_list	= proxy->meta;

		proxy->meta			= (void *)w;
		proxy->ptcp_proxy		= NULL;
	}

	return proxy;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
