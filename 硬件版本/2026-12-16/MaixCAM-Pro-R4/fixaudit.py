from pathlib import Path
p=Path('audit76.py')
s=p.read_text('utf-8-sig')
s=s.replace(' test=[]',' test=[]\n ids={m["primitiveId"] for k,c in parts("final-parts.json").items() if k in {"U2","U3","U9"} for m in c["pads"] if m["net"]=="DATA"}')
s=s[:s.index('  d=max(abs')] + '''  ar=[i+1 for i,n in enumerate(r['path'])if n=='ARC']
  d=max(abs(m-n)if type(m)!=str else 0 if m==n else 999 for i,(m,n) in enumerate(zip(r['path'],v['path'])) if i not in ar)
  ad=max(abs(r['path'][i]-v['path'][i]) for i in ar)
  assert d<=.041 and ad<.0005
  test.append(dict(id=json.loads(k)[1],sameTrack=v['refs'][0],reference=v['refs'][1],currentPad=v['refs'][1]in ids,pathDeltaMm=round(d*u,7),angleDeltaDeg=round(ad,7)))
''' + s[s.index(' assert len(test)==6'):]
s=s.replace("assert all(sum(q['pathDeltaMm']<.000002 for q in test if q['sameTrack']==track)==1 for track in {q['sameTrack']for q in test})","assert {q['reference']for q in test if q['currentPad']}==ids and len(ids)==3\n assert all(q['pathDeltaMm']<.000002 for q in test if q['currentPad'])\n assert all(sum(q['currentPad']for q in test if q['sameTrack']==track)==1 for track in {q['sameTrack']for q in test})")
s=s.replace('Relay text moved off the fuse symbol.','Label cleared from the fuse symbol.')
p.write_text(s,'utf-8')

