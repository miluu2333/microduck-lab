"""Validate every included digest and the original EDA export. No external I/O."""
from pathlib import Path
import hashlib,sys
D=Path(__file__).resolve().parent
def sha(p):
 with p.open('rb')as h:
  d=hashlib.sha256()
  while b:=h.read(1024*1024):d.update(b)
 return d.hexdigest()
def verify():
 bad=[];n=0;size=0;seen=set()
 for line in (D/'SHA256SUMS.txt').read_text('utf8').splitlines():
  digest,name=line.split('  ',1)
  f=D/name
  if not f.resolve().is_relative_to(D.resolve())or name in seen:raise ValueError(name)
  seen.add(name)
  if not f.is_file()or f.is_symlink()or sha(f)!=digest:
   bad.append(name);continue
  n+=1;size+=f.stat().st_size
 if bad:raise ValueError(bad)
 e=D/'MaixCAM_Pro_分路供电_未布线.epro2'
 if sha(e)!='693520f72743d48710e7498436283039ebf7c7fc8a9382ba4391a5e46b853da1':raise ValueError(e)
 print('OK',n,'files',size,'bytes. Archive integrity only. Not a hardware acceptance.')
if __name__=='__main__':verify()

