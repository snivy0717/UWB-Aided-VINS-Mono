# One aligned RangeNet precision-range observation.一个对齐的 RangeNet 精确范围观测。
# header.stamp uses the phone CLOCK_BOOTTIME time base after offline alignment.使用离线对齐后的手机 CLOCK_BOOTTIME 时间基准。
std_msgs/Header header

# Original RangeNet node identifiers. Do not remap responder_id here.原始 RangeNet 节点标识符。不要在此处重新映射responder_id。
uint32 requester_id
uint32 responder_id

# Original RangeNet range result and quality fields.原始 RangeNet 范围结果和质量字段。
uint8 range_status
float64 precision_range_m
float64 precision_range_error_estimate_m
uint16 noise
uint16 vpeak
float64 snr_db

# Original and rollover-unwrapped P4xx embedded timestamps.原始和翻转解包的 P4xx 嵌入时间戳。
uint32 embedded_timestamp_raw_ms
uint64 embedded_timestamp_unwrapped_ms

# RangeNet host timestamp retained for synchronization diagnostics.保留 RangeNet 主机时间戳用于同步诊断。
float64 host_timestamp_s
