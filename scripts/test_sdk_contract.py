#!/usr/bin/env python3
"""Configure-policy controls; no SDK or GPU is required."""
import subprocess,tempfile,unittest
from pathlib import Path
MODULE=Path(__file__).resolve().parents[1]/'cmake/GpuNamSdkContract.cmake'
SHA='a'*40
SHA256=SHA+'b'*24
class SdkContractTests(unittest.TestCase):
 def check(self,values,ok,reason=''):
  with tempfile.TemporaryDirectory() as d:
   f=Path(d)/'contract.cmake'
   f.write_text(''.join(f'set({k} "{v}")\n' for k,v in values.items())+f'include("{MODULE}")\ngpu_nam_validate_sdk_contract()\n')
   p=subprocess.run(['cmake','-P',str(f)],capture_output=True,text=True)
   self.assertEqual(p.returncode==0,ok,p.stdout+p.stderr)
   if reason:self.assertIn(reason," ".join(p.stderr.split()))
 def test_default_compatibility(self):self.check({},True)
 def test_matching_source(self):
  for sha in (SHA, SHA256):
   with self.subTest(length=len(sha)):
    self.check(dict(GPU_NAM_USE_INSTALLED_PULP='ON',GPU_NAM_EXPECTED_PULP_SOURCE_SHA=sha,PULP_SDK_SOURCE_GIT_SHA=sha),True)
 def test_missing_source(self):
  for sha in (SHA, SHA256):
   with self.subTest(length=len(sha)):
    self.check(dict(GPU_NAM_USE_INSTALLED_PULP='ON',GPU_NAM_EXPECTED_PULP_SOURCE_SHA=sha),False,'does not match')
 def test_wrong_source(self):
  for sha in (SHA, SHA256):
   with self.subTest(length=len(sha)):
    self.check(dict(GPU_NAM_USE_INSTALLED_PULP='ON',GPU_NAM_EXPECTED_PULP_SOURCE_SHA=sha,PULP_SDK_SOURCE_GIT_SHA='b'*len(sha)),False,'does not match')
 def test_source_prefix_does_not_match(self):
  for expected, installed in ((SHA256, SHA), (SHA, SHA256)):
   with self.subTest(expected_length=len(expected)):
    self.check(dict(GPU_NAM_USE_INSTALLED_PULP='ON',GPU_NAM_EXPECTED_PULP_SOURCE_SHA=expected,PULP_SDK_SOURCE_GIT_SHA=installed),False,'does not match')
 def test_invalid_source(self):
  for sha in ('short', '0', SHA256[:-1], SHA256+'a', SHA256.upper()):
   with self.subTest(sha=sha):
    self.check(dict(GPU_NAM_EXPECTED_PULP_SOURCE_SHA=sha),False,'full lowercase')
 def test_source_mode_refused(self):
  for sha in (SHA, SHA256):
   with self.subTest(length=len(sha)):
    self.check(dict(GPU_NAM_EXPECTED_PULP_SOURCE_SHA=sha),False,'installed-SDK mode')
 def test_stamped_provider_absent(self):self.check(dict(GPU_NAM_USE_INSTALLED_PULP='ON',GPU_NAM_EXPERIMENTAL_STAMPED_WAVENET='ON'),False,'Dawn shared-I/O provider')
 def test_stamped_provider_present(self):self.check(dict(GPU_NAM_USE_INSTALLED_PULP='ON',GPU_NAM_EXPERIMENTAL_STAMPED_WAVENET='ON',PULP_GPU_AUDIO_HAS_DAWN_SHARED_IO='ON'),True)
 def test_wrong_vellum_identity(self):self.check(dict(GPU_NAM_USE_INSTALLED_PULP='ON',GPU_NAM_EXPECTED_VELLUM_VERSION='9.9.9',Vellum_VERSION='0.2.2'),False,'Vellum package version')
if __name__=='__main__':unittest.main()
