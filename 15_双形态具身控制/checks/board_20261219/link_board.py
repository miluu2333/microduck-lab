import paramiko, os, sys, shlex, getpass
from pathlib import Path
HOST=os.getenv("MAIX_HOST","192.0.2.10")
APP="/maixapp/apps/microduck"
WORK="/tmp/duck_verify_1219"
class Pin(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self,client,hostname,key):
        if key.fingerprint!='SHA256:cl1vUE4w7kY8V35fT8OkxrENTbsDnuHyfJmz8uBt1Jw':
            raise RuntimeError("board key mismatch")
def connect():
    c=paramiko.SSHClient()
    c.set_missing_host_key_policy(Pin())
    c.connect(HOST,username="root",password=os.getenv("MAIX_PASS") or getpass.getpass("Board login password: "),allow_agent=False,look_for_keys=False,timeout=20,banner_timeout=20)
    return c
def run(c,cmd):
    _,out,err=c.exec_command(cmd,timeout=90)
    b=out.read()
    e=err.read()
    if e: print(e.decode(errors='replace'),file=sys.stderr)
    if out.channel.recv_exit_status(): raise RuntimeError(b[-900:])
    return b
def upload(c,files):
    run(c,"mkdir -p -m 700 "+WORK)
    for file in files:
        p=Path(file)
        i,o,e=c.exec_command('cat > '+WORK+'/'+shlex.quote(p.name))
        i.write(p.read_bytes())
        i.channel.shutdown_write()
        if o.channel.recv_exit_status(): raise RuntimeError(e.read())
if __name__=="__main__":
    with connect() as c:
        upload(c,sys.argv[2:])
        print(run(c,'cd '+WORK+'; '+sys.argv[1]).decode(errors='replace'))



def check_camera_exclusive(c):
    active=run(c,"ps | grep -E '/maixapp/apps/[^ ]+/' | grep -v -E 'grep|launcher_daemon' || true")
    if active.strip():
        raise RuntimeError("Close the desktop and foreground apps via MaixVision before camera testing.")
