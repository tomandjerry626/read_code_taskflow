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

#define MVBSLOG_MODULE MVBSLOG_MODULE_SECURITY

#include <mvbs/utils/time.h>
#include <core/core.h>
#include <discovery/sddp.h>
#include <security/security.h>

static void ptcp_check_authtoken_status(void *arg)
{
	struct participant *ptcp		= (struct participant *)arg;
	struct participant_proxy *ptcp_proxy	= NULL;

	/* no ptcp_proxy need to check authtoken */
	if (ptcp->proxy_cnt_on_authtoken_request == 0) {
		pr_verb("security timer stop: [%s].", ptcp_get_name(ptcp));
		return; /* stop timer */
	}

	ptcp_foreach_proxy(ptcp, ptcp_proxy) {
		if (ptcp_proxy->authtoken.checked == 1 || ptcp_proxy_is_local(ptcp_proxy)) {
			continue;
		}

		if (!ptcp_proxy_authtoken_is_ready(ptcp_proxy)) {
			pr_debug("The [%s]'s proxy [%s] authtoken is not ready, still waiting",
					ptcp_get_name(ptcp), ptcp_proxy_get_name(ptcp_proxy));

			/* Try to request authtoken of this ptcp_proxy again */
			ptcp_proxy_authtoken_generate(ptcp_proxy, ptcp);

			continue;
		}

		/* ptcp_proxy authtoken is ready, start EDP */

		/* if is Dclient, no need to send heartbeat/acknack */
		if (!ptcp_proxy_is_dclient(ptcp_proxy)) {
			ptcp_dpde_on_remote_online(ptcp, ptcp_proxy);
		}

		/* For this ptcp_proxy, authtoken checking has been done */
		ptcp_proxy->authtoken.checked = 1;
		ptcp->proxy_cnt_on_authtoken_request--;

		pr_info("The [%s]'s proxy [%s] authtoken is ready, and there are %d proxy isn't ready",
			ptcp_get_name(ptcp), ptcp_proxy_get_name(ptcp_proxy),
			ptcp->proxy_cnt_on_authtoken_request);
	}

	mvbs_timer_restart(ptcp, ptcp->security_td);
}

int32_t ptcp_security_init(struct participant *ptcp)
{
	if (ptcp == NULL) {
		return -ERR_INVALID;
	}

	if (!ptcp_security_is_enabled(ptcp)) {
		ptcp->security_td = TIMER_DESC_INVALID;
		return 0;
	}

	ptcp->security_td = mvbs_timer_create(ptcp, ptcp_check_authtoken_status, ptcp, 0);
	if (ptcp->security_td == TIMER_DESC_INVALID) {
		pr_err(ERR_NOMEM, "Fail to create timer for ptcp [%s] security",
							   ptcp_get_name(ptcp));
		return false;
	}

	ptcp->proxy_cnt_on_authtoken_request = 0;

	return 0;
}

uint32_t ptcp_security_get_mask(struct participant *ptcp)
{
	uint32_t security_mask = PARTICIPANT_SECURITY_ATTRIBUTES_MASK_DEFAULT;

	if (ptcp_security_is_enabled(ptcp)) {
		security_mask |= PARTICIPANT_SECURITY_ATTRIBUTES_FLAG_IS_VALID;
	}

	return security_mask;
}

uint32_t ptcp_security_get_mask_plugin(struct participant *ptcp)
{
	uint32_t security_mask_plugin = PARTICIPANT_SECURITY_ATTRIBUTES_MASK_DEFAULT;

	if (ptcp_security_is_enabled(ptcp)) {
		security_mask_plugin |= PARTICIPANT_SECURITY_ATTRIBUTES_FLAG_IS_VALID;
	}

	return security_mask_plugin;
}

#include <mvbs/sections/stop_sec_data.h>
#include <mvbs/sections/stop_sec_const.h>
#include <mvbs/sections/stop_sec_bss.h>
#include <mvbs/sections/stop_sec_code.h>
