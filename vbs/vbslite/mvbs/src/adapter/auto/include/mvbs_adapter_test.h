#ifndef MVBS_ADAPTER_TEST_H
#define MVBS_ADAPTER_TEST_H

#include <autosar_intf.h>
#include "mvbs_adapter_base.h"

#define MVBS_TEST_INTF_ENABLE

#ifdef MVBS_TEST_INTF_ENABLE

/* Restart the current mvbs instance. */
static inline void mvbs_system_reset(void)
{
	autosar_system_reset();
}

/* Get the cpu load of mvbs running on. */
static inline uint8_t mvbs_get_cpu_load(void) { return 0; }

static inline uint32_t mvbs_get_system_tick(void) { return 0; }

static inline uint32_t mvbs_get_system_freq(void) { return (uint32_t)(-1); }

static inline uint32_t mvbs_get_tick_diff_us(uint32_t start, uint32_t end)
{
	(void)start;
	(void)end;

	return 0;
}

#else
static inline void mvbs_system_reset(void) { }

static inline uint8_t mvbs_get_cpu_load(void) { return 0; }

static inline uint32_t mvbs_get_system_tick(void) { return 0; }

static inline uint32_t mvbs_get_system_freq(void) { return (uint32_t)(-1); }

static inline uint32_t mvbs_get_tick_diff_us(uint32_t start, uint32_t end)
{
	(void)start;
	(void)end;

	return 0;
}
#endif

#endif /* !MVBS_ADAPTER_TEST_H */
