from pathlib import Path
p=Path('verify12.py');s=p.read_text("utf-8-sig")
for orig,new in [["round(s,3)","round(s,4)"]]:
 if orig not in s:raise Exception(orig)
 s=s.replace(orig,new)
p.write_text(s,"utf-8")

