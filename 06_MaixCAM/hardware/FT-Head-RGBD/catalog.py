import subprocess,tempfile,sys
from lxml import html
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
 for p in sys.argv[1:]:
  a=subprocess.run([r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe','--headless','--disable-gpu','--no-first-run','--no-default-browser-check','--user-data-dir='+td+'/edge','--virtual-time-budget=10000','--dump-dom','https://dl.sipeed.com/shareURL/'+p],capture_output=True,timeout=28)
  if a.stdout:print(' '.join(html.fromstring(a.stdout.decode()).xpath('//body//text()[not(ancestor::script)]'))[:1150])
  else: print(a.stderr[-150:])
