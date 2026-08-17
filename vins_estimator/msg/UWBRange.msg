# One aligned RangeNet precision-range observation.
# header.stamp uses the phone CLOCK_BOOTTIME time base after offline alignment.
std_msgs/Header header

# Original RangeNet node identifiers. Do not remap responder_id here.
uint32 requester_id
uint32 responder_id

# Original RangeNet range result and quality fields.
uint8 range_status
float64 precision_range_m
float64 precision_range_error_estimate_m
uint16 noise
uint16 vpeak
float64 snr_db

# Original and rollover-unwrapped P4xx embedded timestamps.
uint32 embedded_timestamp_raw_ms
uint64 embedded_timestamp_unwrapped_ms

# RangeNet host timestamp retained for synchronization diagnostics.
float64 host_timestamp_s
