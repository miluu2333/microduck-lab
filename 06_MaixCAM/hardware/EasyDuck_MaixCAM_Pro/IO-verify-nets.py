import sys,json,pathlib
p=pathlib.Path(sys.argv[1]); read=lambda f: json.loads((p/f).read_text(encoding="utf-8-sig"))
board=read("PCB-external-io-readback.json"); eda={c['designator']:c for c in board['components']}
sch={c['designator']:c for f in p.glob("IO-verify-*.json") for c in read(f.name)['result']['components'] if c['designator']}
for r in sorted(eda.keys()|sch.keys()):
 if r not in eda or r not in sch:
  print('MISSING',r);continue
 s={x['number']:x['net'] or '' for x in sch[r]['pins'] if x['net']}; b={x['padNumber']:x['net'] or '' for x in eda[r]['pads'] if x['net']}
 for k in sorted(s.keys()|b.keys()):
  if s.get(k)!=b.get(k):print(r,k,'SCH',s.get(k),'PCB',b.get(k))
print('SCH',len(sch),'PCB',len(eda),'fixed holes',len(board['copper']['fills']),'tracks',len(board['copper']['lines']))
