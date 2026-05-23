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

#ifndef MVBS_RTPS_TIME_H
#define MVBS_RTPS_TIME_H

#include <mvbs/base_type.h>

#define RTPS_TIME_MS_PER_SEC	(uint32_t)(1000)
#define RTPS_TIME_US_PER_MS	(uint32_t)(1000)
#define RTPS_TIME_NS_PER_US	(uint32_t)(1000)

#define RTPS_TIME_US_PER_SEC	((uint32_t)(RTPS_TIME_MS_PER_SEC * RTPS_TIME_US_PER_MS))
#define RTPS_TIME_NS_PER_SEC	((uint32_t)(RTPS_TIME_US_PER_SEC * RTPS_TIME_NS_PER_US))
#define RTPS_TIME_NS_PER_MS	((uint32_t)(RTPS_TIME_NS_PER_US  * RTPS_TIME_US_PER_MS))

#define RTPS_TIME_FRACTION_PER_SEC	(4294967296ULL)		// 2 ^ 32

/* mvbs_time
 * format {seconds, nanoseconds}, for internal use
 */
struct mvbs_time {
	int32_t		seconds;	/* seconds */
	uint32_t	nanosec;	/* nanoseconds */
};

/* rtps_time
 * complies with the RTPS specification
 * format {seconds, fraction}, for external use
 */
struct rtps_time {
	int32_t		seconds;	/* seconds */
	uint32_t	fraction;	/* fraction */
};

typedef struct mvbs_time		mvbs_time_t;
typedef struct mvbs_time		mvbs_duration_t;

typedef struct rtps_time		rtps_time_t;
typedef struct rtps_time		rtps_duration_t;

#define RTPS_TIME_INVALID_SEC		-1
#define RTPS_TIME_INFINITE_SEC		0x7FFFFFFF

#define RTPS_TIME_INVALID_NSEC		0xFFFFFFFFU
#define RTPS_TIME_INFINITE_NSEC		0xFFFFFFFFU

#define	DURATION_INFINITE_SEC		0x7fffffff;
#define	DURATION_INFINITE_NSEC		0x7fffffffU;

#define	DURATION_ZERO_SEC
#define DURATION_ZERO_NSEC

#define RTPS_TIME_ZERO			{ 0, 0 }
#define RTPS_TIME_INVALID		{RTPS_TIME_INVALID_SEC, RTPS_TIME_INVALID_NSEC}
#define RTPS_TIME_INFINITE		{RTPS_TIME_INFINITE_SEC, RTPS_TIME_INFINITE_NSEC}

static inline bool mvbs_time_is_infinite(const struct mvbs_time *t)
{
	return (t->seconds == RTPS_TIME_INFINITE_SEC) &&
		(t->nanosec == RTPS_TIME_INFINITE_NSEC);
}

static inline mvbs_time_t mvbs_time_sub(mvbs_time_t t1, mvbs_time_t t2)
{
	mvbs_time_t delta;

	if (t1.nanosec > t2.nanosec) {
		delta.nanosec = t1.nanosec - t2.nanosec;
		delta.seconds = t1.seconds - t2.seconds;
	} else {
		delta.nanosec = RTPS_TIME_NS_PER_SEC - t2.nanosec + t1.nanosec;
		delta.seconds = t1.seconds - t2.seconds - 1;
	}

	return delta;
}

static inline bool mvbs_time_equal(const mvbs_time_t *t1, const mvbs_time_t *t2)
{
	return ((t1->seconds == t2->seconds) && (t1->nanosec == t2->nanosec));
}

static inline int32_t mvbs_time_cmp(mvbs_time_t t1, mvbs_time_t t2)
{
	if (t1.seconds > t2.seconds) {
		return 1;
	}

	if (t1.seconds < t2.seconds) {
		return -1;
	}

	/* t1.seconds == t2.seconds */
	if (t1.nanosec > t2.nanosec) {
		return 1;
	}

	if (t1.nanosec < t2.nanosec) {
		return -1;
	}

	return 0;
}

extern const mvbs_duration_t	MVBS_TIME_SPDP_DEFAULT_REMOTE_LEASE_DURATION;
extern const mvbs_duration_t	MVBS_TIME_SPDP_MAX_REMOTE_LEASE_DURATION;

extern const rtps_duration_t	RTPS_TIME_SPDP_DEFAULT_REMOTE_LEASE_DURATION;
extern const rtps_duration_t	RTPS_SPDP_MAX_REMOTE_LEASE_DURATION;

/* fraction -> nanosec <=> fraction * 10^9 / 2^32
 * a * b / 2^32
 * a (u32) = aH << 16 | aL = aH * 2^16 + aL
 * b (u32) = bH << 16 | bL = bH * 2^16 + bL
 * a * b (u64) = (aH << 16 | aL) * (bH << 16 | bL)
 *       = aH * bH * 2^32 + aH * bL * 2^16 + aL * bH * 2^16 + aL * bL
 *       = aL * bL + (aH * bL + aL * bH) * 2^16 + (aH * bH) * 2^32
 *       = aL * bL + (aH * bL + aL * bH) << 16 + (aH * bH) << 32
 *       = p0 + p1 << 16 + p2 << 16 + p3 << 32
 * p0 = aL * bL
 * p1 = aH * bL
 * p2 = aL * bH
 * p3 = aH * bH
 *
 * a * b (u64) / 2^32 = a * b >> 32 = (The upper 32 bits of a*b) = high_32
 * high_32(u32) = (p0 + p1 << 16 + p2 << 16 + p3 << 32) >> 32
 *              = p3 + (p1 >> 16) + (p2 >> 16) + array
 * array = ((p0 >> 16) + (p1 & 0xFFFF) + (p2 & 0xFFFF)) >> 16
 * Take the sum of the high 16 of the three numbers,
 * If mid_sum exceeds 65536, a carry will be generated
 *
 *   bits 31‥16     bits 15‥0
 * -------------------------------
 * │ p0 >> 16     │ p0 & 0xFFFF  │  <- p0 = aL*bL
 * │ p1 & 0xFFFF  │              │  <- (p1<<16) low 16
 * │ p2 & 0xFFFF  │              │  <- (p2<<16) low 16
 * -------------------------------
 */
static inline uint32_t mvbs_mul_u32_u32_shr32(uint32_t a, uint32_t b)
{
	uint32_t aH = a >> 16;
	uint32_t aL = a & 0xFFFFU;
	uint32_t bH = b >> 16;
	uint32_t bL = b & 0xFFFFU;

	uint32_t p0 = aL * bL;
	uint32_t p1 = aL * bH;
	uint32_t p2 = aH * bL;
	uint32_t p3 = aH * bH;

	/* If mid_sum exceeds 65536, a carry will be generated */
	uint32_t mid_sum = (p0 >> 16) + (p1 & 0xFFFFU) + (p2 & 0xFFFFU);

	return p3 + (p1 >> 16) + (p2 >> 16) + (mid_sum >> 16);
}

static inline uint32_t rtps_time_fraction_to_nanosec(uint32_t fraction)
{
	/* fraction * RTPS_TIME_NS_PER_SEC / 2^32 */
	return mvbs_mul_u32_u32_shr32(fraction, RTPS_TIME_NS_PER_SEC);
}

/* This function is not used and does not need to be optimized for the time being. */
static inline uint32_t mvbs_time_nanosec_to_fraction(uint32_t nanosec)
{
	uint64_t reseult = ((uint64_t)nanosec * RTPS_TIME_FRACTION_PER_SEC) / RTPS_TIME_NS_PER_SEC;

	return (uint32_t)(reseult);
}

static inline struct mvbs_time rtps_time_convert_to_mvbs_time(struct rtps_time *time)
{
	struct mvbs_time mvbs_time;

	mvbs_time.seconds = time->seconds;
	mvbs_time.nanosec = (time->fraction == 0xFFFFFFFFU) ? 0xFFFFFFFFU :
				rtps_time_fraction_to_nanosec(time->fraction);
	return mvbs_time;
}

static inline struct rtps_time mvbs_time_convert_to_rtps_time(struct mvbs_time *time)
{
	struct rtps_time rtps_time;

	rtps_time.seconds = time->seconds;
	rtps_time.fraction = (time->nanosec == 0xFFFFFFFFU) ? 0xFFFFFFFFU :
				mvbs_time_nanosec_to_fraction(time->nanosec);
	return rtps_time;
}

static inline uint32_t mvbs_duration_to_interval_ms(const mvbs_duration_t *duration)
{
	return duration->seconds * RTPS_TIME_MS_PER_SEC +
	       duration->nanosec / RTPS_TIME_NS_PER_MS;
}

static inline bool mvbs_duration_is_infinite(const mvbs_duration_t *duration)
{
	return mvbs_time_is_infinite(duration);
}

/*
 * return:
 *	left < right, return -1
 *	left = right, return 0
 *	left > right, return 1
 */
static inline int32_t mvbs_duration_compare(const mvbs_duration_t *left,
					    const mvbs_duration_t *right)
{
	if (mvbs_duration_is_infinite(left)) {
		if (mvbs_duration_is_infinite(right)) {
			return 0;
		} else {
			return 1;
		}
	}

	if (mvbs_duration_is_infinite(right)) {
		return -1;
	}

	if (left->seconds > right->seconds) {
		return 1;
	} else if (left->seconds < right->seconds) {
		return -1;
	} else {
		if (left->nanosec > right->nanosec) {
			return 1;
		} else if (left->nanosec < right->nanosec) {
			return -1;
		} else {
			return 0;
		}
	}
}

static inline bool mvbs_duration_greater(const mvbs_duration_t *left,
					 const mvbs_duration_t *right)
{
	return mvbs_duration_compare(left, right) == 1;
}

static inline bool mvbs_duration_less(const mvbs_duration_t *left,
				      const mvbs_duration_t *right)
{
	return mvbs_duration_compare(left, right) == -1;
}

static inline bool rtps_time_is_infinite(const struct rtps_time *t)
{
	return (t->seconds == RTPS_TIME_INFINITE_SEC) &&
	       (t->fraction == RTPS_TIME_INFINITE_NSEC);
}

static inline bool rtps_duration_is_infinite(const rtps_duration_t *duration)
{
	return rtps_time_is_infinite(duration);
}

/*
 * return:
 *	left < right, return -1
 *	left = right, return 0
 *	left > right, return 1
 */
static inline int32_t rtps_duration_compare(const rtps_duration_t *left,
					    const rtps_duration_t *right)
{
	if (rtps_duration_is_infinite(left)) {
		if (rtps_duration_is_infinite(right)) {
			return 0;
		} else {
			return 1;
		}
	}

	if (rtps_duration_is_infinite(right)) {
		return -1;
	}

	if (left->seconds > right->seconds) {
		return 1;
	} else if (left->seconds < right->seconds) {
		return -1;
	} else {
		if (left->fraction > right->fraction) {
			return 1;
		} else if (left->fraction < right->fraction) {
			return -1;
		} else {
			return 0;
		}
	}
}

#endif /* !__MVBS_RTPS_TIME_H__ */
