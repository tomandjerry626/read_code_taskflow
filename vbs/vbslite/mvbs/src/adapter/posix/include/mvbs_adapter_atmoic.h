#ifndef MVBS_ADAPTER_ATOMIC_H
#define MVBS_ADAPTER_ATOMIC_H

#include "mvbs_adapter_base.h"
#include <stdatomic.h>		/* For C11 support */

typedef atomic_int                                 mvbs_atomic_int32_t;
typedef atomic_uintptr_t                           mvbs_atomic_uintptr_t;

static inline int32_t mvbs_atomic_read(mvbs_atomic_int32_t *var)
{
	return atomic_load(var);
}

static inline int32_t mvbs_atomic_add(mvbs_atomic_int32_t *var, int32_t i)
{
	return atomic_fetch_add(var, i);
}

static inline int32_t mvbs_atomic_sub(mvbs_atomic_int32_t *var, int32_t i)
{
	return atomic_fetch_sub(var, i);
}

static inline void mvbs_atomic_set(mvbs_atomic_int32_t *var, int32_t val)
{
	atomic_store(var, val);
}

static inline bool mvbs_atomic_cmp_and_set(mvbs_atomic_int32_t *var,
					   int32_t old_value, int32_t new_value)
{
	return atomic_compare_exchange_strong(var, &old_value, new_value);
}

static inline bool mvbs_atomic_ptr_cmp_and_set(mvbs_atomic_uintptr_t *var,
					       void *old_value, void *new_value)
{
	return atomic_compare_exchange_strong(var, (uintptr_t *)&old_value,
						   (uintptr_t)new_value);
}

#endif /* !MVBS_ADAPTER_ATOMIC_H */
