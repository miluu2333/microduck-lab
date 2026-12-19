"use strict";
const $=id=>document.getElementById(id), canvas=$("stage"), ctx=canvas.getContext("2d");
const records=JSON.parse($("samples").textContent);
const write=(id,s)=>{$(id).textContent=s;};
const valid=(p,n)=>Array.isArray(p)&&p.length>=n&&p.slice(0,n).every(v=>Number.isFinite(v)&&Math.abs(v)<10000);
const fmt=v=>Number(v).toFixed(2);
const num=v=>Number(v).toLocaleString("zh-CN");
const pin=(v,min,max)=>Math.max(min,Math.min(max,v));
const fail=m=>{throw new Error(m);};
let grid,quality,cloud,historyXY,mode="map",frame;
let sourceId,dist,parent,sourceCell,deepest,reachable,target,route,unsafe,canPlan;
let blindCells,strict=false;
function footprint(){
  const w=grid.width,h=grid.height;
  const r=(quality.form==="roll"?.20:.16)/grid.resolution+Math.SQRT2,rad=Math.floor(r);
  const mask=new Uint8Array(w*h),sum=new Uint16Array((w+1)*h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=y*(w+1)+x;
    sum[i+1]=sum[i]+(grid.grid[y][x]==="0");
  }
  const spans=Array.from({length:2*rad+1},(_,y)=>Math.floor(Math.sqrt(Math.max(0,r*r-(y-rad)**2))));
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=y*w+x;if(code(i)!=="1")continue;
    if(y<rad||x<rad||y+rad>=h||x+rad>=w){mask[i]=1;continue;}
    for(let j=0;j<spans.length;j++){
      const base=(y-rad+j)*(w+1)+x;
      if(sum[base+spans[j]+1]>sum[base-spans[j]]){mask[i]=1;break;}
    }
  }
  return mask;
}
let az=-.60,el=.88,zoom=1,offsetX=0,offsetY=0,drag=null,requestID=0;
let bx,by,span,scl,ox,oy,W,H;
const raster=document.createElement("canvas");
function readGrid(input){
  const sim=input?.format==="MicroDuck-ToF-1"&&input.source==="simulation";
  const g=sim?input:input?.map;
  const q=sim?{form:g.form,mode:"simulation",warning:[]}:input?.quality;
  if(!sim&&q?.mode!=="read_only")fail("请使用本项目的控制台地图或 ToF 只读回放地图。");
  if(!g||!Number.isInteger(g.width)||!Number.isInteger(g.height)||g.width<2||g.height<2||
     g.width>700||g.height>700||!(g.resolution>=.005&&g.resolution<=1)||!Number.isFinite(g.resolution)||
     !valid(g.origin,2)||!Number.isInteger(g.frames)||g.frames<0||!Array.isArray(g.grid)||g.grid.length!==g.height||
     !g.grid.every(r=>typeof r==="string"&&r.length===g.width&&/^[0-3]+$/.test(r))||
     !(g.coverage>=0&&g.coverage<=1)||!Number.isFinite(g.coverage)||!["walk","roll"].includes(q.form))fail("栅格尺寸、单位或形态无效。");
  if(!sim&&!(Array.isArray(q.warning)&&q.warning.every(t=>typeof t==="string")))fail("缺少定位质量记录。");
  if(g.trace&&(!Array.isArray(g.trace)||g.trace.length>20000||!g.trace.every(p=>valid(p,2))))fail("轨迹坐标无效。");
  return [g,q];
}
function readCloud(buffer){
  if(!buffer)return null;
  const head=new TextDecoder("ascii").decode(new Uint8Array(buffer,0,Math.min(buffer.byteLength,2048)));
  const end=/end_header\r?\n/.exec(head);
  if(!end||!head.startsWith("ply")||!head.includes("format binary_little_endian 1.0"))fail("需要项目导出的二进制 PLY 点云。");
  const header=head.slice(0,end.index).split(/\r?\n/);
  const count=Number(header.find(s=>/^element vertex \d+$/.test(s))?.split(" ")[2]);
  const offset=end.index+end[0].length;
  const props=header.filter(s=>s.startsWith("property ")).join("/");
  if(props!=="property float x/property float y/property float z/property uchar red/property uchar green/property uchar blue"||
     !Number.isInteger(count)||count<0||count>3000000||offset+15*count!==buffer.byteLength)fail("点云格式或点数与文件长度不符。");
  const input=new DataView(buffer),step=Math.max(1,Math.ceil(count/90000)), points=[];
  for(let i=0;i<count;i++){
    const at=offset+i*15;
    const x=input.getFloat32(at,true),y=input.getFloat32(at+4,true),z=input.getFloat32(at+8,true);
    if(!Number.isFinite(x+y+z)||Math.max(Math.abs(x),Math.abs(y),Math.abs(z))>1000)fail("点云包含异常坐标。");
    if(i%step===0)points.push([x,y,z]);
  }
  points.sort((a,b)=>a[2]-b[2]);
  return {count,points};
}
function readCSV(text,g){
  const lines=text.trim().split(/\r?\n/);
  if(!lines.shift().startsWith("seq,time_s,x_m,y_m,z_m,yaw_rad,")||lines.length>20000)fail("请提供 trajectory.csv 格式的轨迹。");
  const track=lines.map(r=>r.split(",").slice(2,4).map(v=>v.trim()===""?NaN:Number(v)));
  if(track.length!==g.frames||!track.every(p=>valid(p,2)))fail("轨迹帧数或坐标与地图不符。");
  if(track.length&&valid(g.pose,2)&&Math.hypot(track.at(-1)[0]-g.pose[0],track.at(-1)[1]-g.pose[1])>.015)fail("轨迹终点与地图位姿不符。");
  return track;
}
function cell(x,y){
  const c=Math.floor((x-grid.origin[0])/grid.resolution),r=Math.floor((y-grid.origin[1])/grid.resolution);
  return r<0||c<0||r>=grid.height||c>=grid.width?-1:r*grid.width+c;
}
function pos(i){
  return [grid.origin[0]+(i%grid.width+.5)*grid.resolution,grid.origin[1]+(Math.floor(i/grid.width)+.5)*grid.resolution];
}
function code(i){return grid.grid[Math.floor(i/grid.width)][i%grid.width];}
function bfs(){
  const n=grid.width*grid.height,w=grid.width;
  const queue=new Int32Array(n);
  dist=new Int32Array(n).fill(-1);parent=new Int32Array(n).fill(-1);reachable=0;deepest=-1;
  sourceCell=valid(grid.pose,3)?cell(...grid.pose):-1;
  canPlan=sourceCell>=0&&code(sourceCell)==="1"&&(!strict||!blindCells[sourceCell])&&(quality.mode==="simulation"||
    (quality.quality==="relative_estimate"&&quality.error===null&&quality.icp_lost===0&&quality.accepted===grid.frames&&grid.frames>1));
  if(!canPlan)return;
  queue[reachable++]=sourceCell;dist[sourceCell]=0;
  for(let head=0;head<reachable;head++){
    const u=queue[head];deepest=u;
    for(const v of [u+1,u-1,u+w,u-w]){
      if(v<0||v>=n||dist[v]!==-1||(strict&&blindCells[v])||Math.abs((u%w)-(v%w))>1||code(v)!=="1")continue;
      dist[v]=dist[u]+1;parent[v]=u;queue[reachable++]=v;
    }
  }
}
function inputCoords(i){
  if(i<0){$("x").value="";$("y").value="";return;}
  const [x,y]=pos(i);$("x").value=x.toFixed(3);$("y").value=y.toFixed(3);
}
function plan(i){
  route=[];target=-1;unsafe=false;
  let label="";
  if(!canPlan)label=strict&&blindCells[sourceCell]?"起点机身范围内有未知格，当前无法规划。":"定位不完整或起点不可通行，已停用路径计算。";
  else if(i<0)label="目标超出图幅，请选择浅色通行格。";
  else if(code(i)!=="1")label="目标是"+({"0":"未知区域","2":"障碍物","3":"保护区"})[code(i)]+"，请选择通行格。";
  else if(strict&&blindCells[i])label="这个位置靠近未知区域，请选择浅色通行格。";
  else if(dist[i]<0)label="目标与当前位姿之间没有连续通行格。";
  else{
    target=i;inputCoords(i);
    for(let j=i;j>=0;j=parent[j])route.push(j);
    route.reverse();unsafe=route.some(i=>blindCells[i]);
    label=unsafe?"中心线旁有未知格，不能确认机身有足够空间。":"绿色路径经过已知通行格，按上下左右四个方向计步。";
  }
  $("result").classList.toggle("warn",unsafe||!route.length);write("result",label);
  write("steps",route.length?num(route.length-1):"—");
  write("metres",route.length?fmt((route.length-1)*grid.resolution)+" m":"—");
  $("save").disabled=!route.length;draw();
}
function rasterize(){
  const w=grid.width,h=grid.height;
  raster.width=w;raster.height=h;
  const c=raster.getContext("2d"),im=c.createImageData(w,h);
  const pal=[[37,56,64],[220,236,228],[255,140,88],[136,124,113]];
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const k=j*w+i,at=((h-j-1)*w+i)*4;
    let rgb=pal[strict&&blindCells[k]?3:Number(grid.grid[j][i])];
    if($("heat").checked&&dist[k]>=0){
      const t=dist[k]/Math.max(1,dist[deepest]);rgb=[226-137*t,245-84*t,242-41*t];
    }
    im.data.set(rgb,at);im.data[at+3]=255;
  }
  c.putImageData(im,0,0);
}
function fit(){
  let left=grid.width,right=-1,bottom=grid.height,top=-1;
  for(let j=0;j<grid.height;j++)for(let i=0;i<grid.width;i++){
    if(!"12".includes(grid.grid[j][i]))continue;
    left=Math.min(left,i);right=Math.max(right,i);bottom=Math.min(bottom,j);top=Math.max(top,j);
  }
  if(right<left){right=grid.width-1;left=0;bottom=0;top=grid.height-1;}
  bx=grid.origin[0]+(left+right+1)*.5*grid.resolution;
  by=grid.origin[1]+(bottom+top+1)*.5*grid.resolution;
  span=Math.max(1,(Math.max(right-left,top-bottom)+6)*grid.resolution);
  az=-.60;el=.88;zoom=1;offsetX=offsetY=0;draw();
}
const palette=Array.from({length:90},(_,i)=>{
  const t=i/89;
  const a=t<.55?[45,111,131]:[54,209,185],b=t<.55?[54,209,185]:[255,205,99];
  return "rgb("+a.map((v,j)=>Math.round(v+(b[j]-v)*(t<.55?t/.55:(t-.55)/.45))).join(",")+")";
});
function draw(){
  if(!grid)return;
  W=canvas.clientWidth;H=canvas.clientHeight;
  if(W<2||H<2)return;
  const dpr=Math.min(2,window.devicePixelRatio||1);
  canvas.width=Math.round(W*dpr);canvas.height=Math.round(H*dpr);
  const c=ctx;c.setTransform(dpr,0,0,dpr,0,0);c.lineCap="round";c.lineJoin="round";
  const flat=mode==="map";
  scl=Math.min(W,H)/span*zoom*(flat?1:.78);
  ox=W/2+offsetX;oy=H/2+offsetY+(flat?0:H*.055);
  const ca=Math.cos(az),sa=Math.sin(az),st=Math.sin(el),ct=Math.cos(el);
  function project(x,y,z=0){
    x-=bx;y-=by;
    if(flat)return [ox+x*scl,oy-y*scl];
    return [ox+(x*ca-y*sa)*scl,oy-((x*sa+y*ca)*st+z*ct)*scl];
  }
  function stroke(line,color,width,dashed=false){
    if(!line.length)return;
    c.beginPath();for(const p of line)c.lineTo(...p);
    c.strokeStyle=color;c.lineWidth=width;
    c.setLineDash(dashed?[6,4]:[]);c.stroke();c.setLineDash([]);
  }
  const [x0,y0]=grid.origin,x1=x0+grid.width*grid.resolution,y1=y0+grid.height*grid.resolution;
  if(flat){
    c.imageSmoothingEnabled=false;c.drawImage(raster,...project(x0,y1),(x1-x0)*scl,(y1-y0)*scl);
  }
  const step=scl>170?.25:scl>80?.5:1;
  for(let i=Math.ceil(x0/step)*step;i<=x1;i+=step)stroke([project(i,y0),project(i,y1)],flat?"#688c9833":"#6387925c",.85);
  for(let i=Math.ceil(y0/step)*step;i<=y1;i+=step)stroke([project(x0,i),project(x1,i)],flat?"#688c9833":"#6387925c",.85);
  if(!flat&&cloud){
    const k=pin(scl*.028,1.5,4.6);
    for(const [x,y,z] of cloud.points){
      const [u,v]=project(x,y,z);
      if(u<0||u>W||v<0||v>H)continue;
      c.fillStyle=palette[pin(Math.round(z*148),0,89)];c.fillRect(u-k/2,v-k/2,k,k);
    }
  }
  if($("trace").checked&&historyXY.length){
    const path=historyXY.map(([x,y])=>project(x,y,.018));
    stroke(path,"#352e25aa",4.4);stroke(path,"#ffcb50",2.4);
  }
  if(route.length){
    const path=route.map(i=>project(...pos(i),.032));
    stroke(path,"#103d34",5.5);stroke(path,"#1be4aa",3.1);
    const [x,y]=path.at(-1);
    c.beginPath();c.arc(x,y,6,0,Math.PI*2);c.fillStyle="#17e6ab";c.fill();c.lineWidth=2.6;c.strokeStyle="#103d34";c.stroke();
  }
  if(valid(grid.pose,3)){
    const [x,y,a]=grid.pose,u=project(x,y,.038),v=project(x+Math.cos(a),y+Math.sin(a),.038);
    c.save();c.translate(...u);c.rotate(Math.atan2(v[1]-u[1],v[0]-u[0]));c.beginPath();
    c.moveTo(12,0);c.lineTo(-8,-8);c.lineTo(-5,0);c.lineTo(-8,8);c.closePath();c.fillStyle="#ffd040";c.fill();c.lineWidth=2.4;c.strokeStyle="#1d282b";c.stroke();c.restore();
  }
  if(flat){
    let unit=1;while(scl*unit>W*.24)unit/=2;while(scl*unit<34)unit*=2;
    c.fillStyle="#17282ee6";c.fillRect(6,H-38,scl*unit+24,36);
    c.fillStyle="#f1f7f4";c.font="12px Segoe UI, sans-serif";c.fillText(unit+" m",18,H-18);
    c.fillRect(18,H-12,scl*unit,2);
    const x=W-40,y=W<480?37:H-32;
    c.fillStyle="#17282ee6";c.fillRect(x-12,y-29,50,58);
    stroke([[x,y-16],[x,y],[x+15,y]],"#c0e2df",1.8);
    c.fillStyle="#eefaf6";c.fillText("Y",x-4,y-18);c.fillText("X",x+18,y+4);
  }
  write("caption",flat?Math.round(zoom*100)+"%  ·  "+grid.width+" × "+grid.height:Math.round(zoom*100)+"%  ·  "+num(cloud?.points.length||0)+" 点");
}
function view(next){
  mode=next;
  const flat=mode==="map";
  $("mapTab").setAttribute("aria-pressed",String(flat));$("cloudTab").setAttribute("aria-pressed",String(!flat));
  $("heat").disabled=!flat||!canPlan;$("legend").hidden=!flat;$("pointLegend").hidden=flat;
  canvas.classList.toggle("cloud",!flat);
  write("how",flat?"点选通行格 · 拖动平移":"拖动旋转 · 按 + / − 缩放");
  canvas.setAttribute("aria-label",flat?"占用地图，可点选目标或输入坐标":"三维点云，颜色表示点的高度，可拖动旋转");
  fit();
}
function loadMap(reader,file,kind,id,csv){
  const [g,q]=readGrid(reader),pointset=readCloud(file);
  if(pointset&&q.vertices!=null&&q.vertices!==pointset.count)fail("点云数量与记录不一致。请选择同一目录的配套文件。");
  const path=csv?readCSV(csv,g):(g.trace||[]);
  grid=g;quality=q;cloud=pointset;sourceId=id;historyXY=path;drag=null;
  $("error").hidden=true;
  for(const b of document.querySelectorAll("[data-sample]"))b.setAttribute("aria-pressed",String(b.dataset.sample===id));
  const sim=q.mode==="simulation";
  write("source",kind);write("form",q.form==="roll"?"轮滑":"步行");
  write("resolution",Math.round(grid.resolution*10000)/100+" cm / 格");
  write("coverage",(grid.coverage*100).toFixed(2)+"%");write("frames",num(grid.frames));
  write("points",cloud?num(cloud.count):"未载入");
  write("origin",valid(grid.pose,3)?"从记录终点出发  X "+fmt(grid.pose[0])+" m   Y "+fmt(grid.pose[1])+" m":"无有效起点");
  $("cloudTab").disabled=!cloud?.count;
  $("trace").disabled=!historyXY.length;$("trace").checked=!!historyXY.length;$("heat").checked=false;
  blindCells=footprint();strict=sim;$("strict").checked=strict;
  $("strict").disabled=!sim&&(q.quality!=="relative_estimate"||q.error!==null);
  updateSearch();
  const warning=sim?"仿真 ToF 与模拟器位姿。图幅包含房间外的区域。":
    [q.error||"",...q.warning].filter(Boolean).join(" ")||"IMU 与 ICP 提供相对位姿。尚未验证实物走行精度。";
  write("quality",String(warning).slice(0,340));$("quality").classList.toggle("warn",!sim||!canPlan);
  inputCoords(-1);route=[];view("map");
  const proposed=valid(g.path?.at?.(-1),2)?cell(...g.path.at(-1)):-1;
  plan(!sim&&proposed>=0&&dist[proposed]>=0?proposed:deepest);
}
function updateSearch(){
  bfs();rasterize();
  for(const key of ["far","x","y","route","heat"])$(key).disabled=!canPlan;
  if(mode==="cloud")$("heat").disabled=true;
  write("area",canPlan?fmt(reachable*grid.resolution**2)+" m²":"—");
}
$("strict").onchange=()=>{
  strict=$("strict").checked;updateSearch();
  const i=target;
  if(i<0||!canPlan)inputCoords(-1);
  plan(i>=0&&canPlan?i:deepest);
};
function sample(id){
  requestID++;
  const record=records[id],buffer=record.cloud?Uint8Array.from(atob(record.cloud),c=>c.charCodeAt(0)).buffer:null;
  const names={physics:"MuJoCo",ft:"FT 三件等质量对照",quick:"快速运动学"};
  const kind=id==="corridor"?"合成走廊 · IMU + ICP · 只读回放":record.data.quality?
    (record.data.quality.input==="npz"?"录制数据":"帧流记录")+" · IMU + ICP · 只读回放":
    (names[record.data.engine]||"仿真")+" · 模拟 ToF · "+fmt(record.data.time_s)+" s";
  loadMap(record.data,buffer,kind,id);
}
function error(message){write("error",message);$("error").hidden=false;}
$("input").onchange=async e=>{
  const files=Array.from(e.currentTarget.files);e.currentTarget.value="";
  if(!files.length)return;
  const request=++requestID;
  try{
    const set={};
    for(const f of files){
      const ext=f.name.toLowerCase().split(".").pop();
      const max={json:6,ply:46,csv:5};
      if(!Object.hasOwn(max,ext)||set[ext])fail("请选择一个地图 JSON，可同时选择一个配套 PLY 和一个轨迹 CSV。");
      if(f.size>max[ext]*1024*1024)fail("文件过大，请缩短录制时长或分段导出。");
      set[ext]=f;
    }
    if(!set.json)fail("需要一个地图 JSON 文件。");
    const raw=JSON.parse(await set.json.text()),cloudFile=await set.ply?.arrayBuffer(),csv=await set.csv?.text();
    if(request!==requestID)return;
    loadMap(raw,cloudFile,"本地文件 · "+set.json.name,"local",csv);
  }catch(err){if(request===requestID)error(err instanceof SyntaxError?"无法解析地图 JSON。":err.message);}
};
$("load").onclick=()=>$("input").click();
for(const b of document.querySelectorAll("[data-sample]"))b.onclick=()=>sample(b.dataset.sample);
$("mapTab").onclick=()=>view("map");$("cloudTab").onclick=()=>view("cloud");
$("heat").onchange=()=>{rasterize();draw();};$("trace").onchange=draw;
$("far").onclick=()=>plan(deepest);$("fit").onclick=fit;
$("route").onclick=()=>{
  const x=$("x").valueAsNumber,y=$("y").valueAsNumber;
  if(!Number.isFinite(x+y)){plan(-1);write("result","请填写两个有效的目标坐标。");return;}
  plan(cell(x,y));
};
for(const key of ["x","y"]){
  $(key).onkeydown=e=>{if(e.key==="Enter")$("route").click();};
  $(key).oninput=()=>{if(route.length){plan(-1);write("result","坐标已更改，请重新找路径。");}};
}
$("save").onclick=()=>{
  if(!route.length||!canPlan)return;
  const payload={format:"MicroDuck-Reference-Path-1",read_only:true,units:"m",form:quality.form,source:sourceId,
    localization:quality.mode==="simulation"?"simulation":"relative_estimate",sides_unknown:unsafe,exclude_unknown_rim:strict,
    warning:$("quality").textContent,resolution:grid.resolution,start_pose:grid.pose.slice(0,3),
    centres:route.map(i=>pos(i).map(v=>Number(v.toFixed(6)))),steps:route.length-1};
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(payload)],{type:"application/json"}));
  a.download="MicroDuck-BFS-"+quality.form+".json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
};
function scale(factor){
  const next=pin(zoom*factor,.6,5);
  offsetX*=next/zoom;offsetY*=next/zoom;zoom=next;draw();
}
$("in").onclick=()=>scale(1.25);$("out").onclick=()=>scale(.8);
canvas.addEventListener("wheel",e=>{e.preventDefault();scale(e.deltaY<0?1.1:1/1.1);},{passive:false});
canvas.onpointerdown=e=>{
  if(drag||e.button!==0)return;
  canvas.setPointerCapture(e.pointerId);drag={id:e.pointerId,x:e.clientX,y:e.clientY,ox:offsetX,oy:offsetY,az,el,moved:false};
};
canvas.onpointermove=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(Math.hypot(dx,dy)<5&&!drag.moved)return;
  drag.moved=true;canvas.classList.add("drag");
  if(mode==="map"){offsetX=drag.ox+dx;offsetY=drag.oy+dy;}
  else{az=drag.az+dx*.012;el=pin(drag.el+dy*.008,.08,1.56);}
  if(!frame)frame=requestAnimationFrame(()=>{frame=0;draw();});
};
function end(e){
  if(!drag||drag.id!==e.pointerId)return;
  const click=!drag.moved&&mode==="map"&&e.type==="pointerup";
  drag=null;canvas.classList.remove("drag");
  if(click){
    const r=canvas.getBoundingClientRect();
    const i=cell(bx+(e.clientX-r.left-ox)/scl,by-(e.clientY-r.top-oy)/scl);
    inputCoords(i);plan(i);
  }
}
for(const event of ["pointerup","lostpointercapture","pointercancel"])canvas.addEventListener(event,end);
new ResizeObserver(()=>draw()).observe(canvas);
sample(Object.keys(records)[0]);
