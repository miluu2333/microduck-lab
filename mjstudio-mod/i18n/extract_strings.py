"""Extract candidate UI string literals from MuJoCo Studio sources."""
import os, re, sys, collections, json

SRC = r'D:\资料\MicroDuck\mjstudio-mod\src\studio'
files = []
for root, dirs, fs in os.walk(SRC):
    for f in fs:
        if f.endswith('.cc') or f.endswith('.h'):
            if '_test' in f:
                continue
            files.append(os.path.join(root, f))

lit_re = re.compile(r'"(?:[^"\\]|\\.)*"')

# functions whose first string argument is a user visible label
label_funcs = [
    'Text', 'TextWrapped', 'TextDisabled', 'TextColored', 'TextUnformatted', 'LabelText',
    'BulletText', 'Button', 'SmallButton', 'InvisibleButton', 'Checkbox', 'RadioButton',
    'Selectable', 'MenuItem', 'BeginMenu', 'BeginTabItem', 'BeginCombo', 'CollapsingHeader',
    'TreeNode', 'SliderFloat', 'SliderFloat2', 'SliderFloat3', 'SliderInt', 'SliderInt2',
    'InputFloat', 'InputFloat2', 'InputFloat3', 'InputInt', 'InputText', 'Combo', 'SectionHeader',
    'Begin', 'BeginChild', 'SetTooltip', 'BeginTooltip', 'PlotLines', 'TextLink', 'SeparatorText',
    'PushID', 'BeginTable', 'TableSetupColumn', 'ArrowButton', 'ColorEdit3', 'ColorEdit4',
    'DragFloat', 'DragFloat2', 'DragInt', 'InputScalar', 'SetNextWindowSize', 'Bullet',
]

hits = collections.defaultdict(lambda: {'count': 0, 'where': []})

for path in files:
    with open(path, encoding='utf-8', errors='ignore') as fh:
        text = fh.read()
    rel = path.replace(SRC, '')
    for lineno, line in enumerate(text.splitlines(), 1):
        # skip comment-only lines
        stripped = line.strip()
        if stripped.startswith('//') or stripped.startswith('*'):
            continue
        lits = lit_re.findall(line)
        if not lits:
            continue
        if ('ImGui::' in line or 'SectionHeader(' in line or 'Gui' in line
                or 'AddLog' in line or 'SetError' in line or 'snprintf' in line):
            for lit in lits:
                key = lit[1:-1]
                if len(key) < 2:
                    continue
                hits[key]['count'] += 1
                if len(hits[key]['where']) < 3:
                    hits[key]['where'].append(f'{rel}:{lineno}')

out = [{'text': k, 'count': v['count'], 'where': v['where']} for k, v in hits.items()]
out.sort(key=lambda d: (-d['count'], d['text']))
dst = r'D:\资料\MicroDuck\mjstudio-mod\i18n\candidates.json'
os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, 'w', encoding='utf-8') as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
print('candidates:', len(out))
for d in out[:25]:
    print(f"{d['count']:3d}  {d['text'][:80]}")
