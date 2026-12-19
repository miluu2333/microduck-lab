"use strict";
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const show = (id,display) => $(id).hidden = !display;
const txt = (id,t) => $(id).textContent = t;
const finite = v => Number.isFinite(v);
const fixed = (v,n=2) => finite(v) ? (Math.abs(v)<.5*10**-n?0:v).toFixed(n) : "—";
const degrees = v => fixed(v*180/Math.PI,0);
const clock = t => [Math.floor(t/60), Math.floor(t%60)].map(v=>String(v).padStart(2,"0")).join(":");
const client = [...crypto.getRandomValues(new Uint8Array(12))].map(v=>v.toString(16).padStart(2,"0")).join("");
const labels = {centering:"收速",idle:"待机",manual:"遥控",line:"巡线",look:"视觉云台",explore:"探索建图",mission:"寻找红标",goal:"地图导航",brain:"PC 推理",pulse:"短动作"};
let key="", lan="", state=null, grid=null, seq=0, view="body", tab="manual", bad=0, speaking=0;
let point=null, lastOnline=0, toastTimer, lastMap=-1, lastPhoto=-1, lastLog="", photoUrls={}, waiting=false;
let voiceDraft=null, voiceTimer;
let gesture=0, axis=null, manualStart=false, sending=false, keys=new Set(), pointer=null, mic=null;
const local = ["127.0.0.1","localhost"].includes(location.hostname);
function notify(message){
  txt("toast",message); show("toast",true); clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>show("toast",false),3600);
}
async function api(path,{body,raw=false,timeout=2800,blob=false,keep=false}={}){
  const headers={"X-Duck-Key":key};
  const options={cache:"no-store",headers,keepalive:keep};
  const ctl=new AbortController();options.signal=ctl.signal;
  if(body!==undefined){
    options.method="POST";headers["Content-Type"]=raw?"application/octet-stream":"application/json";
    options.body=raw?body:JSON.stringify(body);
  }
  const timer=setTimeout(()=>ctl.abort(),timeout);
  try{
    const r=await fetch(path,options);
    if(!r.ok){const err=await r.json().catch(()=>({}));throw new Error(err.error||"服务未响应");}
    return blob?await r.blob():await r.json();
  }finally{clearTimeout(timer);}
}
async function cmd(data,keep=false){
  if(!key||(!state && data.op!=="stop")) throw new Error("尚未连接仿真");
  const s=await api("/api/command",{body:{client,seq:++seq,stamp:state?.stamp,epoch:state?.epoch,...data},timeout:data.op==="reset"?6500:2300,keep});
  accept(s);return s;
}
function owned(){return state && state.owner===client;}
function switchTab(name){
  if(tab==="voice"&&name!=="voice"){
    clearDraft();speaking++;
    if(mic?.state==="recording")mic.stop();
  }
  tab=name;all(".pane").forEach(e=>e.hidden=e.id!==tab);
  all("[data-tab]").forEach(b=>{b.classList.toggle("current",b.dataset.tab===tab);b.setAttribute("aria-pressed",String(b.dataset.tab===tab));});
}
function chooseView(name){
  if(name==="body"&&!state?.body)name="rgb";
  view=name;lastPhoto=-1;
  show("mainImage",view!=="map"&&view!=="cloud");show("mainMap",view==="map");show("cloud",view==="cloud");if(view==="cloud"){drawCloud();fetchCloud();}
  $("mainImage").dataset.view=view;
  $("mainImage").hidden=true;
  all("[data-view]").forEach(b=>{b.classList.toggle("on",b.dataset.view===view);b.setAttribute("aria-pressed",String(b.dataset.view===view));});
  drawMaps();drawMark();photos();
}
function setConnection(online,desc){
  if(!online)clearDraft();
  const e=$("connection");e.className=online?"online":"offline";e.lastElementChild.textContent=desc;
}
function accept(s){
  if(state&&(s.epoch<state.epoch||(s.epoch===state.epoch&&s.stamp<state.stamp)))return;
  if(voiceDraft&&(!s.paused||s.epoch!==voiceDraft.epoch))clearDraft();
  if(!state||s.world_id!==state.world_id||s.form!==state.form||s.engine!==state.engine||s.frame<state.frame){
    const first=!state;
    point=null;grid=null;lastMap=-1;lastPhoto=-1;cloudData=null;cloudStamp=-1;
    state=s;chooseView(s.body?"body":"rgb");
    if(first)webAudioSupport();
  }
  if(state && state.owner===client && s.owner!==client && axis && !manualStart)release(false);
  const prevMode=state?.mode;state=s;lastOnline=performance.now();bad=0;
  if(s.tour&&prevMode!==s.mode){
    if(s.mode==="brain"||s.mode==="look")chooseView("rgb");
    if(s.mode==="goal")chooseView("map");
    if(s.mode==="centering"&&s.body)chooseView("body");
  }
  setConnection(true,s.owner&&!owned()?"他机控制":"仿真在线");
  $("engine").value=s.engine;
  $("review").disabled=!s.paused;
  all("[data-form]").forEach(b=>{b.classList.toggle("selected",b.dataset.form===s.form);b.setAttribute("aria-pressed",String(b.dataset.form===s.form));});
  all("[data-mode]").forEach(b=>b.classList.toggle("chosen",b.dataset.mode===(s.tour?"tour":s.mode)));
  document.querySelector('[data-view="body"]').hidden=!s.body;
  if(!s.body&&view==="body")chooseView("rgb");
  txt("clock",clock(s.pose.t));txt("modeText",labels[s.mode]||s.mode);
  const reason=s.tour?(s.tour+(s.reason===s.tour?"":" · "+s.reason)):s.reason;
  txt("reason",s.render_error||(view==="cloud"&&!s.tour?s.cloud_points+" 点 · 拖动旋转":reason));
  txt("v",fixed(s.cmd[0]));txt("w",fixed(s.cmd[1]));txt("pos",fixed(s.pose.x)+" / "+fixed(s.pose.y));
  txt("yaw",degrees(s.pose.yaw));txt("angles",degrees(s.pose.pan)+" / "+degrees(s.pose.tilt));
  txt("range",fixed(s.distance));txt("laps",s.laps);
  txt("simInfo",(s.engine==="ft"?"FT 等质量 · 6.0 V":s.engine!=="quick"?"MuJoCo · 6.0 V 模型":"运动学模型")+" · "+(s.paused?"已暂停":fixed(s.sim_rate)+"× 实时"));
  txt("driveHint",s.form==="walk"&&s.engine!=="quick"?"上推前进，左右转向 · 步行倒退未标定":"上推前进，下拉后退 · 支持方向键");
  txt("voiceStatus",s.voice?(s.paused?"Whisper · 本机":"只听停车口令"):"仅文字");
  txt("timing",s.inference_ms===null?"模型仅处理本站仿真画面":"最近推理 "+s.inference_ms+" ms · "+(s.backend||"等待结果"));
  let sig=JSON.stringify(s.log);
  if(sig!==lastLog){
    $("log").replaceChildren(...s.log.map(([t,text])=>{
      const li=document.createElement("li"),at=document.createElement("time");
      at.textContent=clock(t);li.append(at,document.createTextNode(text));return li;
    }));
    lastLog=sig;
  }
  const angleDisabled=s.engine!=="quick"&&s.form==="walk";
  document.querySelector(".south").style.opacity=angleDisabled?".18":"1";
  describe();drawMark();drawMaps();if(view==="cloud"&&!cloudData)fetchCloud();
}
function describe(){
  const p=$("provider").value,info=state?.sources?.[p];if(!info)return;
  txt("backendText",info.description);show("fusionWrap",p==="rua");
  $("fusion").disabled=!info.fusion_available;
  if(p==="rua"&&!info.fusion_available)$("fusion").checked=false;
  for(const option of $("provider").options)option.disabled=!state.sources[option.value].available;
}
async function poll(){
  if(key){
    try{accept(await api("/api/state",{timeout:1300}));}
    catch(error){
      if(++bad>=2){setConnection(false,"未连接");if(axis)release(false);}
      if(bad===2)notify(error.message||"连接中断，仿真将自动暂停");
      if(local&&bad>2&&bad%4===0)await localPair().catch(()=>{});
    }
  }
  setTimeout(poll,document.hidden?650:(bad?700:113));
}
async function photos(){
  if(!state||photos.busy||document.hidden||lastPhoto===state.frame)return;
  photos.busy=true;
  const frame=state.frame,expected=view,world=state.world_id;
  try{
    const streams=["rgb","depth"];
    if(view==="body"&&state.body)streams.push("body");
    await Promise.all(streams.map(async stream=>{
      const url=URL.createObjectURL(await api("/"+stream+".jpg",{blob:true}));
      if(world!==state?.world_id){URL.revokeObjectURL(url);return;}
      const old=photoUrls[stream];photoUrls[stream]=url;
      if(stream!=="body")$(stream).src=url;
      if(view===stream){$("mainImage").src=url;show("mainImage",true);}
      if(old)URL.revokeObjectURL(old);
    }));
    if(view===expected&&world===state?.world_id)lastPhoto=frame;
  }catch{}finally{photos.busy=false;}
}
function canvasSize(canvas){
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(2,devicePixelRatio||1);
  if(w===0||h===0)return null;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  }
  const c=canvas.getContext("2d");c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
  return [c,w,h];
}
function drawMark(){
  const r=canvasSize($("mark"));if(!r||view!=="rgb"||!state)return;
  const [c,w,h]=r,d=Math.min(w/320,h/240);c.translate((w-d*320)/2,(h-d*240)/2);c.scale(d,d);
  const {edges,marker}=state.overlay;
  if(edges){c.strokeStyle="#37edab";c.lineWidth=1.8;c.beginPath();c.moveTo(edges[0],edges[2]);c.lineTo(edges[1],edges[2]);c.stroke();}
  if(marker){
    c.strokeStyle="#ffce4a";c.lineWidth=1.6;c.beginPath();c.arc(marker[0],marker[1],8,0,Math.PI*2);c.stroke();
    c.fillStyle="white";c.fillRect(marker[0]-1.6,marker[1]-1.6,3.2,3.2);
  }
}
const raster=document.createElement("canvas");
async function fetchGrid(){
  if(!state||document.hidden||lastMap===state.frame||fetchGrid.busy)return;
  fetchGrid.busy=true;
  const old=state.frame,world=state.world_id;
  try{
    const fresh=await api("/api/map");
    if(world!==state?.world_id)return;
    grid=fresh;
    raster.width=grid.width;raster.height=grid.height;
    const c=raster.getContext("2d"),img=c.createImageData(grid.width,grid.height);
    const palette=[[37,51,56],[219,235,225],[245,143,98],[146,120,104]];
    grid.grid.forEach((row,j)=>{for(let i=0;i<row.length;i++){
      let k=((grid.height-j-1)*grid.width+i)*4,col=palette[Number(row[i])];
      img.data[k]=col[0];img.data[k+1]=col[1];img.data[k+2]=col[2];img.data[k+3]=255;
    }});
    c.putImageData(img,0,0);lastMap=old;
    txt("coverage","已观测 "+fixed(grid.coverage*100,1)+"%");drawMaps();
  }catch{}finally{fetchGrid.busy=false;}
}
function drawMaps(){
  txt("point",point?"目标 "+point.map(v=>fixed(v)).join(", ")+" m":"点地图选择导航目标");
  $("goto").disabled=!point||!grid||!state;
  if(!grid||!state)return;
  for(const element of [$("map"),$("mainMap")]){
    let dims=canvasSize(element);if(!dims)continue;
    const [c,w,h]=dims,size=Math.min(w,h),scale=size/(grid.width*grid.resolution);
    c.translate((w-size)/2,(h-size)/2);
    c.imageSmoothingEnabled=false;c.drawImage(raster,0,0,size,size);
    const px=x=>(x-grid.origin[0])*scale,py=y=>size-(y-grid.origin[1])*scale;
    c.strokeStyle="#829f9950";c.lineWidth=.65;c.beginPath();
    for(let i=0;i<7;i++){c.moveTo(i*scale,0);c.lineTo(i*scale,size);c.moveTo(0,i*scale);c.lineTo(size,i*scale);}c.stroke();
    function path(points,col,lw){
      if(!points?.length)return;
      c.lineWidth=lw;c.lineCap="round";c.lineJoin="round";c.strokeStyle=col;c.beginPath();
      for(const [x,y] of points)c.lineTo(px(x),py(y));c.stroke();
    }
    path(state.trace,"#e7b239",2);
    if(["goal","explore","mission"].includes(state.mode))path(grid.path,"#21b889",3);
    if(point){c.fillStyle="#d7523a";c.beginPath();c.arc(px(point[0]),py(point[1]),5,0,Math.PI*2);c.fill();}
    c.save();c.translate(px(state.pose.x),py(state.pose.y));c.rotate(-state.pose.yaw);
    c.fillStyle="#ffc637";c.strokeStyle="#142229";c.lineWidth=1.4;
    c.beginPath();c.moveTo(10,0);c.lineTo(-6,6);c.lineTo(-3,0);c.lineTo(-6,-6);c.closePath();c.fill();c.stroke();c.restore();
    c.fillStyle="#ffffff";c.font="12px Consolas,monospace";c.fillText("1 m",11,size-18);c.fillRect(11,size-12,scale,2);
  }
}
function selectPoint(e){
  if(!grid)return;
  const r=e.currentTarget.getBoundingClientRect(),size=Math.min(r.width,r.height),
    u=(e.clientX-r.left-(r.width-size)/2)/size,v=(e.clientY-r.top-(r.height-size)/2)/size;
  if(u<0||u>=1||v<0||v>=1)return;
  const col=Math.floor(u*grid.width),row=grid.height-1-Math.floor(v*grid.height);
  if(grid.grid[row][col]!=="1"){notify("请选择浅色可通行区域，可先启动探索建图");return;}
  point=[grid.origin[0]+(col+.5)*grid.resolution,grid.origin[1]+(row+.5)*grid.resolution];
  drawMaps();
  if(e.currentTarget.id==="mainMap")$("map").scrollIntoView({block:"center",behavior:"smooth"});
}

function knob(x,y){
  const scale=$("stick").clientWidth*.282;
  $("knob").style.transform="translate("+x*scale+"px,"+y*scale+"px)";
  $("stick").classList.toggle("active",!!axis);
}
function release(stop=true){
  const had=axis!==null||manualStart;
  gesture++;keys.clear();axis=null;pointer=null;manualStart=false;knob(0,0);
  if(stop&&had)halt();
}
async function halt(){
  clearDraft();release(false);speaking++;
  if(mic?.state==="recording")mic.stop();
  if(!key)return;
  try{await cmd({op:"stop"},true);}
  catch{notify("未收到停车确认，请检查连接");setConnection(false,"未确认");}
}
async function drive(){
  if(!axis||sending||manualStart||!owned()||state.mode!=="manual")return;
  const id=gesture;sending=true;
  const [x,y]=axis;
  try{await cmd({op:"drive",vx:-y*(state.form==="roll"?.25:.23),wz:-x*.55});}
  catch(error){if(id===gesture&&axis){release();notify(error.message);}}
  finally{sending=false;}
}
async function move(x,y){
  if(!state||state.fault||performance.now()-lastOnline>750){notify("请先连接或复位仿真");return;}
  if(state.owner&&!owned()){notify("其他设备正在控制，请先停车");return;}
  const len=Math.max(1,Math.hypot(x,y));x/=len;y/=len;
  if(state.form==="walk"&&state.engine!=="quick")y=Math.min(0,y);
  const first=!axis;axis=[Math.abs(x)<.07?0:x,Math.abs(y)<.07?0:y];knob(...axis);
  if(first){
    manualStart=true;
    const id=++gesture;
    try{
      await cmd({op:"start",mode:"manual"});
      if(gesture!==id||!axis)return;
      manualStart=false;drive();
    }catch(error){if(id===gesture){release();notify(error.message);}}
  }
}
function drag(e){
  const r=$("stick").getBoundingClientRect();
  move((e.clientX-r.left-r.width/2)/(r.width*.32),(e.clientY-r.top-r.height/2)/(r.height*.32));
}
$("stick").onpointerdown=e=>{
  if(pointer!==null||e.button!==0)return;
  e.preventDefault();pointer=e.pointerId;e.currentTarget.setPointerCapture(pointer);drag(e);
};
$("stick").onpointermove=e=>{if(e.pointerId===pointer)drag(e);};
for(const kind of ["pointerup","pointercancel","lostpointercapture"]){
  $("stick").addEventListener(kind,e=>{if(e.pointerId===pointer)release();});
}
function keyMotion(){
  const on=(a,b)=>Number(keys.has(a)||keys.has(b));
  if(keys.size)move(on("ArrowRight","KeyD")-on("ArrowLeft","KeyA"),on("ArrowDown","KeyS")-on("ArrowUp","KeyW"));
  else release();
}
window.addEventListener("keydown",e=>{
  if(e.ctrlKey||e.altKey||e.metaKey||e.isComposing||["INPUT","TEXTAREA","SELECT"].includes(e.target.tagName))return;
  if(e.code==="Space"||e.code==="Escape"){if(!$("pairing").open){e.preventDefault();if(!e.repeat)halt();}return;}
  if(tab!=="manual"||pointer!==null||$("pairing").open||!["KeyW","KeyA","KeyS","KeyD","ArrowUp","ArrowDown","ArrowLeft","ArrowRight"].includes(e.code))return;
  e.preventDefault();if(!e.repeat){keys.add(e.code);keyMotion();}
});
window.addEventListener("keyup",e=>{if(keys.delete(e.code))keyMotion();});
window.addEventListener("blur",()=>{if(axis)release();});
function leave(){
  clearDraft();speaking++;if(mic?.state==="recording")mic.stop();
  if(owned()||manualStart||axis)halt();else release(false);
}
window.addEventListener("pagehide",leave);
document.addEventListener("visibilitychange",()=>{if(document.hidden)leave();});
setInterval(drive,72);
setInterval(async()=>{
  if(document.hidden||!owned()||state.mode==="manual"||waiting||bad>0||axis)return;
  try{await cmd({op:"keep"});}catch{}
},320);
async function task(data){
  if(waiting||!state)return;
  if(state.owner&&!owned()){notify("其他设备正在控制，请先停车");return;}
  waiting=true;
  if(axis)release(false);
  try{
    const result=await cmd(data);
    if(data.op==="reset"&&window.innerWidth<791)window.scrollTo(0,0);
    if(result.tour)chooseView(result.body?"body":"rgb");
    else if(["look","line","mission","brain"].includes(result.mode))chooseView("rgb");
    if(["explore","goal"].includes(result.mode))chooseView("map");
    if(data.op==="start"&&window.innerWidth<791)$("viewport").scrollIntoView({block:"nearest"});
  }catch(error){notify(error.message);$("engine").value=state.engine;}
  finally{waiting=false;}
}
function reconfigure(next){
  if(!state)return;
  if(!state.paused){notify("请先停车，再切换形态或复位场地");$("engine").value=state.engine;return;}
  task({op:"reset",form:state.form,engine:state.engine,...next});
}
$("stop").onclick=halt;
$("exitService").onclick=async()=>{
  if(!local||!window.confirm("关闭本机仿真服务？已连接的手机也将断开。"))return;
  await halt();
  try{
    await api("/api/exit",{body:{op:"exit"}});
    key="";state=null;grid=null;setConnection(false,"服务已关闭");
    txt("reason","已退出，双击启动脚本可重新打开。");
    show("exitService",false);
  }catch(e){notify(e.message);}
};
$("reset").onclick=()=>reconfigure({});
$("engine").onchange=e=>reconfigure({engine:e.target.value});
all("[data-form]").forEach(b=>b.onclick=()=>{if(state?.form!==b.dataset.form)reconfigure({form:b.dataset.form});});
all("[data-view]").forEach(b=>b.onclick=()=>chooseView(b.dataset.view));
all("[data-preview]").forEach(b=>b.onclick=()=>{chooseView(b.dataset.preview);$("viewport").scrollIntoView({block:"center",behavior:"smooth"});});
all("[data-tab]").forEach(b=>b.onclick=()=>{if(axis)release();switchTab(b.dataset.tab);});
all("[data-mode]").forEach(b=>b.onclick=()=>task({op:"start",mode:b.dataset.mode}));
$("goto").onclick=()=>{if(point)task({op:"start",mode:"goal",x:point[0],y:point[1]});};
$("map").onclick=selectPoint;$("mainMap").onclick=selectPoint;
$("saveMap").onclick=()=>{
  if(!grid||!state)return;
  const bundle={format:"MicroDuck-ToF-1",units:"metres, radians",source:"simulation",time_s:state.pose.t,
    form:state.form,engine:state.engine,legend:["unknown","free","occupied","inflated"],...grid,trace:state.trace};
  const a=document.createElement("a");a.download="MicroDuck-"+state.form+"-map.json";
  a.href=URL.createObjectURL(new Blob([JSON.stringify(bundle)],{type:"application/json"}));a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
$("provider").onchange=describe;
$("agentForm").onsubmit=e=>{
  e.preventDefault();
  task({op:"start",mode:"brain",provider:$("provider").value,prompt:$("prompt").value,fusion:$("fusion").checked&&!$("fusion").disabled});
};
all("#targets button").forEach(b=>b.onclick=()=>{
  $("prompt").value="寻找"+b.textContent+"标志并靠近后停稳";
});
all("#voice .samples button").forEach(b=>b.onclick=()=>{
  clearDraft();speaking++;
  if(b.textContent==="停止")halt();else $("word").value=b.textContent;
});
$("wordForm").onsubmit=async e=>{
  e.preventDefault();clearDraft();speaking++;
  const text=$("word").value.trim();if(!text)return;
  if(["停止","停","急停","停车","停下","取消"].includes(text))await halt();
  else if(state?.paused)await task({op:"voice",text});
  else notify("请先停车，再下达新口令");
};
function webAudioSupport(){
  const direct=!!(navigator.mediaDevices?.getUserMedia&&window.MediaRecorder&&window.isSecureContext);
  show("record",direct);
  if(!direct)txt("transcript","局域网页可选择短录音或使用手机键盘听写。");
}
function clearDraft(){
  if(voiceDraft)txt("transcript","候选已取消，未执行。");
  voiceDraft=null;clearTimeout(voiceTimer);show("confirmVoice",false);
}
$("word").oninput=()=>{clearDraft();speaking++;};
$("confirmVoice").onclick=async()=>{
  const d=voiceDraft;clearDraft();
  if(!d||d.id!==speaking||state?.epoch!==d.epoch||!state.paused||document.hidden||tab!=="voice"||
      bad>0||performance.now()>d.until)return;
  speaking++;$("word").value=d.text;txt("transcript","已确认“"+d.text+"”");
  await task({op:"voice",text:d.text});
};
async function speech(blob,id,epoch){
  if(!blob||id!==speaking||state?.epoch!==epoch)return;
  clearDraft();
  if(blob.size>2500000){notify("请使用 2.5 MB 以内的音频");return;}
  txt("transcript","Whisper 正在这台电脑上识别…");
  try{
    const r=await api("/api/speech",{body:blob,raw:true,timeout:32000});
    if(id!==speaking||state?.epoch!==epoch||tab!=="voice"||document.hidden)return;
    txt("transcript","“"+r.text+"” · "+r.reason);$("word").value=r.text;
    if(!r.command){
      if(r.suggestion&&state.paused&&["开始巡线","赛道巡线","开始巡检"].includes(r.suggestion)){
        voiceDraft={text:r.suggestion,id,epoch,until:performance.now()+15000};
        txt("confirmVoice","确认执行“"+r.suggestion+"”");show("confirmVoice",true);
        voiceTimer=setTimeout(clearDraft,15000);
      }
      return;
    }
    if(r.command==="stop")await halt();
    else if(state.paused)await task({op:"voice",text:r.text});
    else txt("transcript","任务运行中只接受停车口令。");
  }catch(error){if(id===speaking)txt("transcript",error.message);}
}
$("audio").onchange=async e=>{
  const file=e.target.files[0];e.target.value="";
  if(!file)return;
  if(!state||state.owner&&!owned()){notify("其他设备正在控制，请使用停车按钮");return;}
  await speech(file,++speaking,state.epoch);
};
$("record").onclick=async()=>{
  if(mic?.state==="recording"){mic.stop();return;}
  if(!state||state.owner&&!owned()){notify("其他设备正在控制，请使用停车按钮");return;}
  clearDraft();const id=++speaking,epoch=state.epoch;
  let stream;
  try{
    stream=await navigator.mediaDevices.getUserMedia({audio:true,video:false});
    if(id!==speaking||state.epoch!==epoch||document.hidden){stream.getTracks().forEach(t=>t.stop());return;}
    const recorder=mic=new MediaRecorder(stream),chunks=[];
    recorder.ondataavailable=e=>chunks.push(e.data);
    recorder.onstop=()=>{
      stream.getTracks().forEach(t=>t.stop());txt("record","开始录音");
      $("record").classList.remove("recording");
      if(chunks.length)speech(new Blob(chunks,{type:recorder.mimeType}),id,epoch);
    };
    recorder.start();txt("record","结束录音并执行");$("record").classList.add("recording");
    setTimeout(()=>{if(recorder.state==="recording")recorder.stop();},5500);
  }catch{if(stream)stream.getTracks().forEach(t=>t.stop());txt("transcript","未能录音，请选取音频或使用键盘听写。");}
};
$("pair").onclick=async()=>{
  show("qr",false);$("pairing").showModal();
  if(!lan){txt("pairHint","要用手机控制，请先关闭本机版，在项目目录双击「手机联调.cmd」。电脑和手机需连接同一个可信 Wi-Fi。");return;}
  txt("pairHint","手机连接同一可信 Wi-Fi 后，用系统相机扫码。此码只在本次服务运行时有效，请勿分享。");
  try{
    const qr=await api("/api/qr.png",{blob:true});
    if($("qr").src)URL.revokeObjectURL($("qr").src);
    $("qr").src=URL.createObjectURL(qr);show("qr",true);
  }catch(e){txt("pairHint",e.message);}
};
$("close").onclick=()=>$("pairing").close();
async function localPair(){
  const r=await api("/api/local");key=r.key;lan=r.phone;
  state=null;lastMap=lastPhoto=-1;
}
async function start(){
  show("pair",local);show("exitService",local);
  try{
    if(local)await localPair();
    else{
      key=location.hash.slice(1)||sessionStorage.getItem("duck")||"";
      if(key){history.replaceState(null,"",location.pathname);sessionStorage.setItem("duck",key);}
    }
    if(!key)throw new Error("请在电脑端点击手机连接后扫码");
  }catch(e){setConnection(false,"未配对");notify(e.message);}
  poll();setInterval(photos,128);setInterval(fetchGrid,480);
}
let cloudData=null,cloudStamp=-1,az=-.72,el=.88,orbit=null;
async function fetchCloud(){
  if(view!=="cloud"||!state||fetchCloud.busy||cloudStamp===state.frame||document.hidden)return;
  const stamp=state.frame,world=state.world_id;fetchCloud.busy=true;
  try{
    const data=await (await api("/api/preview.ply",{blob:true})).arrayBuffer();
    if(world!==state?.world_id)return;
    const text=new TextDecoder("ascii").decode(new Uint8Array(data,0,Math.min(480,data.byteLength)));
    const start=text.indexOf("end_header\n")+11;
    if(start<=10||(data.byteLength-start)%15!==0)throw new Error("点云格式无效");
    const v=new DataView(data);cloudData=[];
    for(let i=start;i<data.byteLength;i+=15){
      const rgb=[v.getUint8(i+12),v.getUint8(i+13),v.getUint8(i+14)];
      const x=v.getFloat32(i,true),y=v.getFloat32(i+4,true),z=v.getFloat32(i+8,true);
      const intensity=Math.min(1.1,Math.max(.4,.55+z*.46));
      let colour=rgb.map(c=>Math.min(255,Math.round((c+12)*intensity*1.55)));
      if(Math.max(...rgb)-Math.min(...rgb)<54&&Math.max(...rgb)<160){
        colour=[Math.round(67+z*66),Math.round(147+z*45),Math.round(162+z*47)];
      }
      cloudData.push([x,y,z,"rgb("+colour.join(",")+")"]);
    }
    cloudStamp=stamp;drawCloud();
  }catch(e){if(view==="cloud")notify(e.message);}
  finally{fetchCloud.busy=false;}
}
function drawCloud(){
  if(view!=="cloud"||!state)return;
  const dims=canvasSize($("cloud"));if(!dims)return;
  const [c,w,h]=dims,scale=Math.min(w/7.1,h/5.6),co=Math.cos(az),si=Math.sin(az),ct=Math.cos(el),st=Math.sin(el);
  const proj=(x,y,z)=>[w/2+(x*co-y*si)*scale,h*.53-((x*si+y*co)*st+(z-.25)*ct)*scale];
  c.lineWidth=.7;c.strokeStyle="#47545a";c.beginPath();
  for(let k=-3;k<=3;k++){
    c.moveTo(...proj(-3,k,0));c.lineTo(...proj(3,k,0));
    c.moveTo(...proj(k,-3,0));c.lineTo(...proj(k,3,0));
  }
  c.stroke();
  const size=Math.max(1.4,scale*.026);
  for(const [x,y,z,color] of cloudData||[]){
    const [u,v]=proj(x,y,z);c.fillStyle=color;c.fillRect(u,v,size,size);
  }
  c.lineWidth=1.8;c.strokeStyle="#ffca48";c.beginPath();
  for(const [x,y] of state.trace)c.lineTo(...proj(x,y,.025));c.stroke();
  const p=state.pose;c.beginPath();c.arc(...proj(p.x,p.y,.12),4,0,Math.PI*2);c.fillStyle="#ffcc47";c.fill();
}
$("cloud").onpointerdown=e=>{e.preventDefault();e.currentTarget.setPointerCapture(e.pointerId);orbit=[e.clientX,e.clientY];};
$("cloud").onpointermove=e=>{
  if(!orbit)return;
  az+=(e.clientX-orbit[0])*.012;el=Math.min(1.55,Math.max(.02,el+(e.clientY-orbit[1])*.011));
  orbit=[e.clientX,e.clientY];drawCloud();
};
$("cloud").onlostpointercapture=()=>orbit=null;
$("review").onclick=async()=>{
  if(!state?.paused||$("review").busy)return;
  const form=state.form,epoch=state.epoch;
  $("review").busy=true;
  try{
    const file=await api("/api/review.html",{blob:true,timeout:12500});
    if(!state?.paused||state.epoch!==epoch)return;
    const a=document.createElement("a");a.download="MicroDuck-"+form+"-离线地图.html";
    a.href=URL.createObjectURL(file);a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),4000);
  }catch(e){notify(e.message);}
  finally{$("review").busy=false;}
};
$("saveCloud").onclick=async()=>{
  if(!state)return;
  try{
    const file=await api("/api/cloud.ply",{blob:true});
    const a=document.createElement("a");a.download="MicroDuck-"+state.form+"-tof.ply";a.href=URL.createObjectURL(file);a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),2000);
  }catch(e){notify(e.message);}
};
setInterval(fetchCloud,870);

window.addEventListener("resize",()=>{drawMaps();drawMark();drawCloud();});
start();

