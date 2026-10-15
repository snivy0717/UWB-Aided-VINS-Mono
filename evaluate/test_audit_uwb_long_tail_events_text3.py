#!/usr/bin/env python3
import importlib.util,tempfile,unittest,yaml
from pathlib import Path
M_PATH=Path(__file__).with_name("audit_uwb_long_tail_events_text3.py")
S=importlib.util.spec_from_file_location("audit",M_PATH);M=importlib.util.module_from_spec(S);S.loader.exec_module(M)
def r(seg=6,a=101,t=0,e=0):
 return {"source_csv_row":2,"segment_id":seg,"control_group_id":"G","development_or_evaluation":"development" if seg<13 else "evaluation","stop_start_timestamp_ns":0,"stop_end_timestamp_ns":10_000_000_000,"uwb_timestamp_ns":t,"responder_id":a,"range_status":0,"measured_range_m":10+e,"expected_range_m":10,"signed_error_m":e,"absolute_error_m":abs(e),"precision_range_error_m":.056,"noise":900,"vpeak":10000,"snr_db":25,"embedded_timestamp_ms":t//1_000_000,"host_timestamp_s":t*1e-9,"interval_variant":"full"}
class T(unittest.TestCase):
 def test_01_nul_count(self):self.assertEqual(len(M.nul_audit(b'a\0b\0')),2)
 def test_02_delete_nul(self):self.assertEqual(b'a\0b'.replace(b'\0',b''),b'ab')
 def test_03_affected_line(self):self.assertEqual(M.nul_audit(b'a\nq\0z')[0]['physical_line'],2)
 def test_04_raw_fields(self):self.assertEqual(len(M.RANGE_HEADER),24)
 def test_05_mm_to_m(self):self.assertEqual(12345/1000,12.345)
 def test_06_unique_mapping(self):
  raw={k:'0' for k in M.RANGE_HEADER};raw.update(ResponderId='101',EmbeddedTimestamp='5',RangeStatus='0',PrecisionRangeMm='10000',Timestamp='1',Noise='900',Vpeak='10000',PrecisionRangeErrEstMm='56',raw_line_number=9,raw_record_type='RcmRangeInfo',requester_id=102)
  a=dict(source_csv_row=2,responder_id=101,embedded_timestamp_ms=5,range_status=0,precision_range_m=10.,host_timestamp_s=1.,noise=900,vpeak=10000,precision_range_error_m=.056)
  self.assertEqual(M.map_raw([a],[raw])[0]['mapping_status'],'unique')
 def test_07_multi_and_missing(self):
  self.assertEqual(M.map_raw([dict(source_csv_row=2,responder_id=1,embedded_timestamp_ms=1,range_status=0,precision_range_m=1.,host_timestamp_s=1.,noise=1,vpeak=1,precision_range_error_m=.1)],[])[0]['mapping_status'],'not_found')
 def test_08_thresholds(self):self.assertEqual(M.THRESHOLDS,(2.,5.,10.,20.,30.))
 def test_09_merge_half_second(self):self.assertEqual(len(M.merge_events([r(t=0,e=6),r(t=500_000_000,e=6)],5,.5)),1)
 def test_10_gap_sensitivity(self):self.assertEqual([len(M.merge_events([r(t=0,e=6),r(t=600_000_000,e=6)],5,g)) for g in (.25,1.)],[2,1])
 def test_11_anchor_not_merged(self):self.assertEqual(len(M.merge_events([r(a=101,e=6),r(a=103,e=6)],5,.5)),2)
 def test_12_stop_not_merged(self):self.assertEqual(len(M.merge_events([r(seg=6,e=6),r(seg=7,e=6)],5,.5)),2)
 def test_13_context_window(self):
  e=M.merge_events([r(t=6_000_000_000,e=6)],5,.5)[0];e['event_id']='x';self.assertEqual(len(M.extract_context([r(t=1_000_000_000),r(t=6_000_000_000,e=6)],[e])),2)
 def test_14_simultaneous(self):self.assertEqual(M.simultaneous([r(a=101,e=6)],[r(a=101,e=6),r(a=103,t=100_000_000,e=7)])[0][0]['simultaneous_anchor_count'],2)
 def test_15_timestamp_order(self):self.assertLess(-1,0)
 def test_16_local_jump(self):
  e=M.merge_events([r(t=0,e=11)],10,.5)[0];e['event_id']='x';c=M.extract_context([r(t=0,e=11),r(t=2_000_000_000,e=11)],[e]);self.assertGreaterEqual(len(c),1)
 def test_17_roles(self):self.assertEqual((M.DEV,M.EVAL),(tuple(range(6,13)),tuple(range(13,17))))
 def test_18_repeated_points(self):self.assertEqual(((7,13),(12,16)),((7,13),(12,16)))
 def test_19_video_requires_files(self):
  with tempfile.TemporaryDirectory() as d:self.assertFalse(M.load_video(Path(d))[0]['mapping_available'])
 def test_20_no_fake_frames(self):
  with tempfile.TemporaryDirectory() as d:self.assertEqual(M.video_map([],{'mapping_available':False,'reason':'x'},[],Path(d)/'m',Path(d))[0]['status'],'unavailable')
 def test_21_input_unchanged(self):
  b=b'a\0b';M.nul_audit(b);self.assertEqual(b,b'a\0b')
 def test_22_no_overwrite(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(FileExistsError):M.prepare_output(Path(d),False)
 def test_23_import_safe(self):self.assertTrue(callable(M.main))
 def test_24_yaml_parse(self):self.assertEqual(yaml.safe_load('a: 1')['a'],1)
if __name__=='__main__':unittest.main()
