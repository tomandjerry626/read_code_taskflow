#ifndef MVBS_DIAG_RECORDER_H
#define MVBS_DIAG_RECORDER_H

#include <mvbs/core.h>

struct rtps_entity_id;

void mvbs_recorder_remote_control(const struct participant_proxy *ptcp_proxy,
				const struct rtps_entity_id *eid_entrance,
				uint16_t	entrance_count,
				const struct rtps_entity_id *eid_export,
				uint16_t	export_count,
				const struct rtps_entity_id *eid_disable,
				uint16_t	disable_count,
				const struct rtps_entity_id *eid_s_disable,
				uint16_t	s_disable_count,
				struct rtps_sn *seq_num);

struct soa_message_info {
	struct rtps_guid     	proxy_guid;	// proxy_guid
	uint64_t             	seq_num;	// rtps data seq_num
	uint64_t             	timestamp;	// forwarding time
	uint8_t             	*data;		// rtps data data
	uint32_t             	vbs_version;	// vbs_version
	struct rtps_entity_id 	weid;		// writer eid
	struct rtps_entity_id 	reid;		// reader eid
	uint16_t             	src_app;	// from src_ip
	uint16_t             	src_port;	// src port
	uint16_t             	dst_app;	// from dst_ip
	uint16_t             	dst_port;	// dst port
	uint16_t             	data_size;	// data size
	uint8_t			type;		// pub/sub  pub=3 sub=4
};

typedef struct {
	struct rtps_entity_id	eid;
	uint64_t		seqnum;
} eid_sequence_entry_t;

void mvbs_recorder_on_data_available(struct soa_message_info *data);

void mvbs_recorder_on_reply_available(void *data, uint16_t size,
				struct participant_proxy *ptcp_proxy);

#endif /* MVBS_DIAG_RECORDER_H */
