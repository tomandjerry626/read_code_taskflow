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

#ifndef MVBS_ADAPTER_BASE_H
#define MVBS_ADAPTER_BASE_H

/* The following header is used to provide the definition of the following, and
 * should keep compatible with supported system.
 *
 * unsigned type        | signed type
 * ---------------------|------------
 * uint8_t              | int8_t
 * uint16_t             | int16_t
 * uint32_t             | int32_t
 * uint64_t             | int64_t
 *
 * NULL
 *
 * bool:  true: 1;        false: 0
 */
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>

/* provide heap info to mvbs stack */
struct mem_region {
	uint8_t		*mr_start;
	uint32_t	mr_size;
};

/*
 * mvbs_get_heap_info provides a struct mem_region list, ends with empty
 * mem_region:
 * struct mem_region {.mr_start = NULL; .mr_size  = 0;};
 */
struct mem_region *mvbs_get_heap_info(void);

/* provide log to mvbs stack */
typedef enum {
	MVBS_LOG_LEVEL_DISABLE	= 0,
	MVBS_LOG_LEVEL_FATAL	= 1,
	MVBS_LOG_LEVEL_ERROR	= 2,
	MVBS_LOG_LEVEL_WARN	= 3,
	MVBS_LOG_LEVEL_INFO	= 4,
	MVBS_LOG_LEVEL_DEBUG	= 5,
	MVBS_LOG_LEVEL_VERBOSE	= 6
} mvbs_log_t;

void mvbs_log_print(uint32_t level, char *buffer);

/* Define the max core numbers mvbs should supported */
#define MVBS_MAX_CORES			1

/* Get the current CPU core ID current task running on. */
static inline uint8_t mvbs_get_core_id(void)
{
	return 0;
}

/*
 * mvbs_get_current_time will fill the parameter struct mvbs_timestamp *time
 * with current time info, and return true.
 * if time == NULL, return false.
 */
bool mvbs_get_current_time(uint32_t *ts_sec, uint32_t *ts_nsec);

/*
 * mvbs_get_session_id provides system running instance id to mvbs stack.
 * This interface should provide a different value with the one of last system
 * booting.
 */
uint64_t mvbs_get_session_id(void);

/* TBD: BIT Operation list */

#endif /* !MVBS_ADAPTER_BASE_H */
