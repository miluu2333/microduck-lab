import json
d=json.load(open(r"D:\资料\MicroDuck\mjstudio-mod\i18n\labels.json",encoding="utf-8"))
for i,x in enumerate(d):
    print(f"{i}|{x['count']}|{','.join(x['calls'])[:28]}|{x['text']}")
