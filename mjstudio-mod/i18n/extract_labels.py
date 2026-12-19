"""Call-site aware extraction of the first string-literal argument of UI calls."""
import os, re, json, collections

SRC = r'D:\资料\MicroDuck\mjstudio-mod\src\studio'
files = []
for root, dirs, fs in os.walk(SRC):
    for f in fs:
        if (f.endswith('.cc') or f.endswith('.h')) and '_test' not in f:
            files.append(os.path.join(root, f))

call_re = re.compile(r'(ImGui::[A-Za-z_][A-Za-z0-9_]*|SectionHeader|GuiText|AddLog|LogInfo|LogWarn|LogError|SetError|Snprintf|snprintf|LabelText)\s*\(')
# literal directly after the opening paren (allow whitespace / casts)
lit_re = re.compile(r'\s*(?:L|MJU|T)?\s*"((?:[^"\\]|\\.)*)"')

rows = collections.OrderedDict()
for path in files:
    rel = path.replace(SRC, '')
    text = open(path, encoding='utf-8', errors='ignore').read()
    for m in call_re.finditer(text):
        fn = m.group(1)
        tail = text[m.end():m.end() + 400]
        lm = lit_re.match(tail)
        if not lm:
            continue
        s = lm.group(1)
        if len(s) < 2 or s.startswith('/') or s.endswith('.ttf'):
            continue
        line = text.count('\n', 0, m.start()) + 1
        e = rows.setdefault(s, {'count': 0, 'calls': [], 'where': []})
        e['count'] += 1
        if fn not in e['calls']:
            e['calls'].append(fn)
        if len(e['where']) < 2:
            e['where'].append(f'{rel}:{line}')

out = [{'text': k, **v} for k, v in rows.items()]
out.sort(key=lambda d: (-d['count'], d['text']))
dst = r'D:\资料\MicroDuck\mjstudio-mod\i18n\labels.json'
json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('label candidates:', len(out))
