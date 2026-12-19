import json
p=r"D:\资料\MicroDuck\mjstudio-mod\i18n\candidates.json"
d=json.load(open(p,encoding="utf-8"))
for i,x in enumerate(d):
    print(f"{i:3d}|{x['count']:2d}|{x['text']}")
