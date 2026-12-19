import asyncio,secrets,contextlib,sys,time,json,socket,threading,select,io
from types import SimpleNamespace
from link_board import *
import numpy as np
import websockets
root=Path(__file__).resolve().parents[3]/'06_MaixCAM'
sys.path.insert(0,str(root/'cloud'))
import vla_server as server
def bridge(chan,origin,addr):
    def relay():
        with socket.create_connection(('127.0.0.1',18765)) as s,chan:
            while True:
                ready,_,_=select.select([s,chan],[],[],30)
                if not ready:break
                for source in ready:
                    buf=source.recv(65536)
                    if not buf:return
                    (chan if source==s else s).sendall(buf)
    threading.Thread(target=relay,daemon=True).start()
def device(c,url,token):
    i,o,e=c.exec_command('cd '+WORK+'; python -Bu ws_board.py '+url+' 2>&1',timeout=65)
    i.write(token+'\n')
    i.channel.shutdown_write()
    data=o.read().decode(errors='replace')
    Path('cloud_board.log').write_text(data.replace(token,'[removed]'),encoding='utf8')
    if o.channel.recv_exit_status(): raise RuntimeError(data[-900:].replace(token,'[removed]'))
    return [json.loads(line) for line in data.splitlines() if line.startswith('{')]
async def main():
    backend=server.OnnxBackend(str(root/'device'/'microduck_app'/'velstand.onnx'))
    token=secrets.token_hex(18)
    args=SimpleNamespace(chunk=8,token=token,record=None)
    stats=server.Stats()
    async def handle(ws):
        await server.handle(ws,backend,args,stats)
    with connect() as c:
        check_camera_exclusive(c)
        upload(c,[root/'protocol.py','ws_board.py'])
        for direct in (True,False):
            host='192.0.2.10' if direct else '127.0.0.1'
            logs=io.StringIO()
            with contextlib.redirect_stdout(logs):
                async with websockets.serve(handle,host,18765,compression=None):
                    if direct:
                        probe=await asyncio.to_thread(run,c,"python -c \"import socket;s=socket.create_connection(('192.0.2.10',18765),3);print('OPEN');s.close()\" 2>/dev/null || echo BLOCKED")
                        if b'OPEN' not in probe:continue
                    else:
                        c.get_transport().request_port_forward('127.0.0.1',18765,handler=bridge)
                    result=await asyncio.to_thread(device,c,'ws://'+host+':18765',token)
            log=logs.getvalue().replace(token,'[removed]')
            Path('cloud_pc.log').write_text(log,encoding='utf8')
            assert '[error]' not in log and result[-1]['stop_ack'] and stats.n==40
            rows=result[1:-1]
            report=dict(transport='direct hotspot' if direct else 'SSH reverse tunnel over hotspot (direct TCP failed)',ready=result[0],frames=stats.n,bytes=stats.bytes_in,stop=result[-1],delta_min=min(r['delta'] for r in rows))
            for key in ('ms','age_ms'):
                report[key+'_p50_p95_max']=np.percentile([r[key] for r in rows],[50,95,100]).tolist()
            report['age_over_chunk']=sum(r['age_ms']>=160 for r in rows)
            report['inference_ms_p50_p95_max']=np.percentile(list(stats.infer_ms),[50,95,100]).tolist()
            print(report)
            Path('cloud.json').write_text(json.dumps(report,indent=2))
            break
if __name__=='__main__':asyncio.run(main())
