import re,os,pathlib
root=pathlib.Path(os.environ['TEMP'])/'codex-maixcam-pro-geometry';s=next(root.glob('*.step')).read_text(errors='ignore').replace('\n','');items=dict(re.findall(r'#(\d+) = (.*?);',s[:130000])); names=[(i,n) for i,n in re.findall(r"#(\d+) = PRODUCT\('([^']*)'",s) if n]; print(len(names));
for j,(i,n) in enumerate(names):
 if j<12 or re.search('-[UHJ][0-9]',n):
  k=16+j*4;print(i,n,*(items.get(str(t)) for t in (k,k+1,k+2)))
print(re.findall(r"[^\n]{0,20}(?:SG20|CV18|SOPH|BGA|Lichee|AX620|\bU1[A-F]?\b)[^\n]{0,30}",(root/'schematic.txt').read_text(errors='ignore'))[:26]);
