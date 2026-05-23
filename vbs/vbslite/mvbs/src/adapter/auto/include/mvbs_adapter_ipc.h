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

#ifndef MVBS_ADAPTER_IPC_H
#define MVBS_ADAPTER_IPC_H

#include <autosar_intf.h>
#include "mvbs_adapter_base.h"

#define MVBS_IPC_J6M_ENABLED

#ifdef MVBS_IPC_J6M_ENABLED

#define MVBS_IPC_J6M_TXBUFSIZE		MVBS_IPC_TXBUFSIZE
#define MVBS_IPC_J6M_RXBUFSIZE		MVBS_IPC_RXBUFSIZE

/*
 * mvbs_ipc_j6m_rx_indication is a routine name of callback. When J6M IPC
 * received a package, and this interface will be called to notify the
 * new package arrived.
 *
 * RECOMMEND: BSW layer implement a weak routine named with
 * mvbs_ipc_j6m_rx_indication, and the real mvbs_ipc_j6m_rx_indication
 * implementation will implementd in mvbs core stack.
 *
 * RETURN: True means that this package has been received by mvbs core stack,
 *         MVBS_EV_RECV should be sent in this case when mvbs event has been
 *         enabled.
 *         False means that this package is invalid, and should be injected.
 *         MVBS_EV_RECV shouldn't be sent in this case when mvbs event has been
 *         enabled.
 */
bool mvbs_ipc_j6m_rx_indication(const uint8_t *buff, uint16_t len);

int32_t mvbs_ipc_j6m_send(void *buff, uint16_t size);
#else
static inline int32_t mvbs_ipc_j6m_send(void *buff, uint16_t size)
{
	(void)buff;
	(void)size;

	return 0;
}
#endif

#endif /* !MVBS_ADAPTER_IPC_H */
