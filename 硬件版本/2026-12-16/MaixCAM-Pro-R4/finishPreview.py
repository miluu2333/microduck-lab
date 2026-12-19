from pathlib import Path
s=Path('pack76.py')
v=s.read_text('utf-8-sig').replace(" data=Path('circuit-'+k+'.svg').read_bytes()",""" data=Path('circuit-'+k+'.svg').read_bytes()
 assert data.count(b'id="gridBg"')==1 and data.count(b'<style>')==1
 data=data.replace(b'<style>',b'<style>#gridBg{display:none} ',1)""").replace('44 个有名网络','44 个网络').replace('出现干涉','存在干涉').replace('两路分别调压。只考虑','只考虑').replace('原板框 62.62 × 46.10 mm','板框 62.62 × 46.10 mm').replace('J6 接入 3S 电池。F1、F2 分别给两个降压支路供电，F4 给独立的 5 V 辅助电源供电。','J6 接入 3S 电池。F1、F2 分别接两路降压电路，F4 接 5 V 辅助电源。').replace('原 J3、J4、J5 的六个焊盘已删除。','J3、J4、J5 原供外接 7.4 V 负载，六个焊盘均已删除。').replace('各自保留开关节点和反馈','开关节点和反馈各自独立').replace('实物待确认','安装前复核').replace('PCB 检查仍未通过','PCB 仍有未连通项').replace('194 项均为未连通。复核','原生 DRC 报告 194 项未连通，未报短路。复核').replace('接 CSP_{bn}。','接 CSP_{bn}。')
s.write_text(v,'utf-8')
s=Path('style76.css')
v=s.read_text('utf-8-sig').replace('height:117.2mm','height:127.5mm').replace('height:96.7mm','height:98.6mm').replace('.points{display:grid;','.points{display:grid;').replace('margin-top:3.1mm','margin-top:4.4mm').replace('.points b{font-size:10.6pt}', '.points b{font-size:10.8pt}#p1 .points{margin-top:6mm}#p1 .points>div{padding-top:3.5mm}#p1 .points p{font-size:9.9pt;line-height:1.66}')
s.write_text(v,'utf-8')

