// Offline local-file checks in an isolated browser context.
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict"),{pathToFileURL}=require("node:url");
const {chromium}=require(process.env.DUCK_PLAYWRIGHT||path.join(process.env.USERPROFILE,".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright"));
const root=path.resolve(__dirname,"../.."),app=pathToFileURL(path.join(root,"离线地图.html")).href;
const checks=path.join(root,"checks"),errors=[],events=[],requests=[];
let page;
async function item(label){
  const data=await page.evaluate(()=>({width:innerWidth,documentWidth:document.documentElement.scrollWidth, 
    size:[$("stage").clientWidth,$("stage").clientHeight],mode,sourceId,canPlan,reachable,target,
    pointCount:cloud?.count||0,route:route.length-1,unsafe,notice:$("result").textContent,
    warnings:$("quality").textContent,form:quality.form}));
  assert(data.documentWidth<=data.width+1);assert(data.size[0]>245&&data.size[1]>222);
  console.log(label,data.size,data.sourceId,data.route,data.reachable);
  events.push({label,...data});return data;
}
async function set(...files){await page.locator("#input").setInputFiles(files.map(f=>path.join(root,f)));}
async function snap(name){await page.screenshot({path:path.join(checks,name+".png"),fullPage:true});}
async function sample(name){await page.click('[data-sample="'+name+'"]');await page.waitForFunction(v=>sourceId===v,name);}
async function run(){
  const browser=await chromium.launch({headless:true,executablePath:process.env.DUCK_EDGE||"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",args:["--disable-background-networking","--no-first-run"]});
  try{
    page=await browser.newPage({viewport:{width:1360,height:935},hasTouch:true,locale:"zh-CN",acceptDownloads:true});
    page.setDefaultTimeout(6500);
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if(/^https?:/.test(r.url()))requests.push(r.url())});
    await page.goto(app);await page.waitForFunction(()=>document.getElementById("steps").textContent!=="—");
    const base=await item("walk");assert.equal(base.pointCount,30175);assert(base.route>10);
    await snap("reader");
    const download=page.waitForEvent("download");await page.click("#save");
    const file=await download;await file.saveAs(path.join(checks,"reader-walk-path.json"));
    const bounds=await page.locator("#stage").boundingBox();
    const pos=await page.evaluate(()=>[ox+(grid.pose[0]-bx)*scl,oy-(grid.pose[1]-by)*scl]);
    await page.mouse.click(bounds.x+pos[0],bounds.y+pos[1]);
    assert.equal((await item("tap-origin")).route,0);
    await page.fill("#x","50");await page.fill("#y","0");await page.click("#route");assert(await page.locator("#save").isDisabled());
    assert((await item("outside")).notice.includes("超出"));
    const obstacle=await page.evaluate(()=>{const row=grid.grid.findIndex(r=>r.includes("2"));return pos(row*grid.width+grid.grid[row].indexOf("2"));});
    await page.fill("#x",String(obstacle[0]));await page.fill("#y",String(obstacle[1]));await page.press("#y","Enter");
    assert((await item("blocked")).notice.includes("障碍"));
    await page.uncheck("#strict");await page.click("#far");
    const relaxed=await item("rim-off");assert(relaxed.unsafe&&relaxed.reachable>base.reachable);
    await page.check("#strict");await page.click("#far");await page.check("#heat");await page.click("#in");await page.click("#fit");
    await sample("roll");assert.equal((await item("roll")).pointCount,34228);
    await page.click("#cloudTab");assert.equal((await item("cloud")).mode,"cloud");
    await snap("reader-cloud");
    const before=await page.evaluate(()=>az);
    await page.mouse.move(bounds.x+202,bounds.y+125);await page.mouse.down();
    await page.mouse.move(bounds.x+257,bounds.y+185,{steps:5});await page.mouse.up();
    assert.notEqual(await page.evaluate(()=>az),before);
    await sample("corridor");const c=await item("corridor");assert(c.unsafe&&c.warnings.includes("低估"));
    await page.check("#strict");assert.equal((await item("unknown-start")).canPlan,false);
    await page.uncheck("#strict");assert(await page.locator("#route").isEnabled());
    await set("mapping_lab/npz_demo/map.json","mapping_lab/npz_demo/surface.ply","mapping_lab/npz_demo/trajectory.csv");
    await page.waitForFunction(()=>sourceId==="local");const local=await item("external");
    assert.equal(local.pointCount,12248);assert.equal(local.route,c.route);assert(await page.locator("#trace").isChecked());
    await set("mapping_lab/loss_demo/map.json");await page.waitForFunction(()=>!canPlan);
    assert(!(await item("loss")).canPlan);assert(await page.locator("#route").isDisabled());
    await set("mapping_lab/npz_demo/map.json","checks/tour/roll.ply");await page.locator("#error").waitFor();
    assert((await page.textContent("#error")).includes("不一致"));assert(await page.locator("#save").isDisabled());
    await set("checks/tour/walk-map.json");await page.waitForFunction(()=>canPlan&&sourceId==="local");
    assert(await page.locator("#cloudTab").isDisabled());assert.equal((await item("grid-only")).pointCount,0);
    await page.setViewportSize({width:390,height:844});await sample("walk");
    await page.waitForTimeout(150);await item("mobile");await snap("reader-mobile");
    await page.setViewportSize({width:320,height:650});await item("compact");
    await page.setViewportSize({width:844,height:390});await item("tablet");
    for(const folder of ["npz_demo","loopback_demo","loss_demo","single_frame"]){
      await page.goto(pathToFileURL(path.join(root,"mapping_lab",folder,"review.html")).href);
      await page.waitForFunction(()=>$("frames").textContent.length>0);
      const row=await item(folder);
      if(["loss_demo","single_frame"].includes(folder))assert(!row.canPlan);
      else assert(row.canPlan&&row.pointCount>0&&row.route>0);
    }
    assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
    fs.writeFileSync(path.join(checks,"reader.json"),JSON.stringify({events,errors,requests},null,2));
  }catch(e){
    console.log(errors);if(page)await snap("reader-error");throw e;
  }finally{await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
