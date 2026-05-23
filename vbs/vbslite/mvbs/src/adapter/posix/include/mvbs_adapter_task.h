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

#ifndef MVBS_ADAPTER_TASK_H
#define MVBS_ADAPTER_TASK_H

#include "mvbs_adapter_base.h"

/* mvbs_core_task sched by two method: */

/* Method 1:
 * Call mvbs_core_task in a periodic task, and the period time should be
 * defined in the macro: MVBS_SCHED_PERIOD_MS
 */

/* Define a period time for MVBS */
#define MVBS_SCHED_PERIOD_MS                        5

/* Method 2:
 * Call mvbs_core_task in a normal task. PLEASE NOTE: mvbs_core_task will be
 * blocked by event waiting, and it will be working by mvbs event triggered.
 * - MVBS_EV_TIMER: A timer event, and its period time defined by
 *                  MVBS_SCHED_PERIOD_MS.
 * - MVBS_EV_RECV;  When a mvbs package received in interrupt, it could send
 *                  this event to notify mvbs core task.
 * - MVBS_EV_SEND;  Not used now.
 */
#define        MVBS_EV_TIMER               (1<<0)
#define        MVBS_EV_RECV                (1<<1)
#define        MVBS_EV_SEND                (1<<2)

bool mvbs_event_init(void);
void mvbs_event_deinit(void);

bool mvbs_event_send(uint32_t ev);
uint32_t mvbs_event_get(void);        /* This is a non-blocking interface. */
uint32_t mvbs_event_wait(void);       /* This is a blocking interface. */

/* In order to ensure safe access to shared resources, a mutual exclusion
 * mechanism is required between the mvbs packet receive interrupt function and
 * mvbs_core_task.
 */
void mvbs_irq_disable(void);  // Try to prevent the Ethernet interrput
void mvbs_irq_enable(void);   // Try to Open the Ethernet interrput

/* Optional: This interface is required, when mvbs application and
 * mvbs_core_task are running in different core, and the no-lock queue is
 * applied.
 */
void mvbs_smp_mb(void);

/* Get current task load, the range of return value in [0, 10000]
 * It means that: 0% ~ 100.00%
 */
static inline uint16_t mvbs_get_task_load(void)
{
	return 0;
}

#endif /* !MVBS_ADAPTER_TASK_H */
