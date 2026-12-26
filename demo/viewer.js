/* Offline review of public, precomputed positions. No scans or network calls. */
"use strict";
const el = id => document.getElementById(id);
const samples = window.TRACES;
const ink = "#272321", dae = "#b71f49", knn = "#086f70";
const pad = x => String(x).padStart(3, "0");
const dist = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
const err = (record, n, model = "dae") => dist(record.xy, record.frames[n-1][model]);
const delta = record => err(record,record.stop) - err(record,record.guard);
const floor = new Image();
let current = 102, frame = 3, overview = false, timer;
const font = '14px "Times New Roman", serif';

function surface(name) {
  const canvas = el(name);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const k = window.devicePixelRatio || 1;
  canvas.width = Math.round(w*k); canvas.height = Math.round(h*k);
  const ctx = canvas.getContext("2d");
  ctx.scale(k,k);
  return {ctx,w,h};
}

function drawMap() {
  if (!floor.naturalWidth) return;
  const {ctx, w, h} = surface("map");
  if (w < 130 || h < 130) return;
  const item = samples[current-1], point = item.frames[frame-1];
  // Calibrated using OpenHPS misc/datapoints.svg. Positive y is up.
  const m = (76.431743 - 25.409688) / 10;
  const fw = 3923 * .060413 / m, fh = 3168 * .06029 / m, topY = (190.1592 + .8408) / m;
  const coords = [item.xy,...item.frames.flatMap(x=>[x.dae,x.knn])];
  let a = Math.min(...coords.map(x=>x[0])), b = Math.max(...coords.map(x=>x[0]));
  let c = Math.min(...coords.map(x=>x[1])), d = Math.max(...coords.map(x=>x[1]));
  if (overview) {a=0;b=fw;c=topY-fh;d=topY;}
  const reserve = overview ? 12: w>480 ? 62:40;
  const scale = Math.min((w-reserve*2)/Math.max(b-a,4.5),(h-2*reserve)/Math.max(d-c,3.5));
  const pos = ([x,y]) => [w/2+(x-(a+b)/2)*scale, h/2-(y-(c+d)/2)*scale];
  const [x0,y0]=pos([0,topY]);
  ctx.globalAlpha=.46;
  ctx.drawImage(floor,x0,y0,fw*scale,fh*scale);ctx.globalAlpha=1;
  const truth = pos(item.xy);
  const estimate = pos(point.dae), nearest = pos(point.knn);
  function line(start,end,color,dash=[],width=2.2) {
    ctx.beginPath();ctx.setLineDash(dash);ctx.moveTo(...start);ctx.lineTo(...end);
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();ctx.setLineDash([]);
  }
  line(estimate,truth,dae);
  line(nearest,truth,knn,[5,4]);
  if (frame>1) {
    const prev = pos(item.frames[frame-2].dae);
    if (dist(prev,estimate)>10) {
      ctx.beginPath();ctx.arc(...prev,5.6,0,Math.PI*2);ctx.fillStyle="#fff";ctx.fill();
      ctx.strokeStyle="#8b7d75";ctx.lineWidth=1.8;ctx.stroke();
    }
  }
  function symbol([x,y],mode,color) {
    ctx.save();ctx.translate(x,y);ctx.beginPath();
    if (mode==="cross") {
      ctx.moveTo(-9,0);ctx.lineTo(9,0);ctx.moveTo(0,-9);ctx.lineTo(0,9);
      ctx.strokeStyle="white";ctx.lineWidth=6;ctx.stroke();
      ctx.strokeStyle=color;ctx.lineWidth=3.2;ctx.stroke();
    } else {
      if(mode==="diamond"){ctx.rotate(Math.PI/4);ctx.rect(-5.8,-5.8,11.6,11.6);}
      else ctx.arc(0,0,7.3,0,Math.PI*2);
      ctx.strokeStyle="white";ctx.lineWidth=2.7;ctx.stroke();ctx.fillStyle=color;ctx.fill();
    }
    ctx.restore();
  }
  symbol(estimate,"circle",dae);symbol(nearest,"diamond",knn);symbol(truth,"cross",ink);
  // Avoid labels on top of points or other annotations.
  const taken = [estimate,truth,nearest].map(([x,y])=>[x-12,y-12,x+12,y+12]);
  taken.push([0,h-39,150,h]);
  function annotate([x,y],t,color,start) {
    ctx.font='bold 14px Georgia, serif';ctx.textBaseline="middle";ctx.textAlign="center";
    const width=ctx.measureText(t).width+14;
    for (let v of [start,-start,2*start,-2*start]) {
      const left=Math.max(5,Math.min(w-width-5,x-width/2));
      const top=y+v-11, right=left+width, bottom=top+22;
      if(top<4||bottom>h-4||taken.some(([l,u,r,b])=>left<r&&right>l&&top<b&&bottom>u))continue;
      taken.push([left,top,right,bottom]);
      ctx.fillStyle="rgba(255,255,255,.96)";ctx.fillRect(left,top,width,22);
      ctx.fillStyle=color;ctx.fillText(t,left+width/2,top+11);break;
    }
  }
  if (!overview) {
    annotate(estimate,"DAE  "+err(item,frame).toFixed(2)+" m",dae,-28);
    annotate(nearest,"WKNN  "+err(item,frame,"knn").toFixed(2)+" m",knn,28);
  }
  const unit = [10,5,2,1,.5,.2].find(t=>t*scale<=Math.min(92,.25*w)) || .1;
  const z = 16+unit*scale;
  ctx.fillStyle="rgba(255,255,255,.9)";ctx.fillRect(6,h-34,z+43,28);
  line([16,h-18],[z,h-18],ink,[],1.8);line([16,h-22],[16,h-14],ink,[],1.5);line([z,h-22],[z,h-14],ink,[],1.5);
  ctx.fillStyle=ink;ctx.textAlign="left";ctx.textBaseline="middle";ctx.font=font;ctx.fillText(unit+" m",z+7,h-18);
  el("map").setAttribute("aria-label","查询 "+current+"，第 "+frame+" 帧，DAE 误差 "+err(item,frame).toFixed(3)+" 米，WKNN 误差 "+err(item,frame,"knn").toFixed(3)+" 米");
}

function plotAll() {
  const {ctx,w,h}=surface("diff");
  if (w <= 50 || h <= 46) return;
  const step=(w-50)/samples.length;
  const y=v=>12+(9-v)*(h-46)/12;
  ctx.font=font;ctx.fillStyle="#665a53";ctx.textAlign="right";ctx.textBaseline="middle";
  for(const v of [9,6,3,0,-3]){
    ctx.fillText((v>0?"+":"")+v+" m",40,y(v));
    ctx.fillStyle=v?"#e9e3db":"#857e75";ctx.fillRect(45,y(v),w-50,1);ctx.fillStyle="#665a53";
  }
  for(const s of samples) {
    const x=45+(s.id-.5)*step, gain=delta(s), active=current===s.id;
    if(active){ctx.fillStyle="#fff0cd";ctx.fillRect(x-Math.max(4,step*.5),2,Math.max(8,step),h-31);}
    ctx.fillStyle=Math.abs(gain)<1e-6?"#9a9189":gain>0?knn:dae;
    ctx.fillRect(x-Math.max(1,.19*step),Math.min(y(0),y(gain)),Math.max(2,.38*step),Math.max(1.4,Math.abs(y(gain)-y(0))));
    if(active||s.repeated) {
      ctx.beginPath();ctx.arc(x,y(gain),active?4:Math.min(3,step*.34),0,2*Math.PI);ctx.fill();
    }
    if(active||([1,20,40,60,80,100,120].includes(s.id)&&Math.abs(current-s.id)*step>29)){
      ctx.textAlign="center";ctx.fillStyle=active?ink:"#786d65";ctx.fillText(pad(s.id),Math.min(w-14,Math.max(50,x)),h-13);
    }
  }
}

function display() {
  const q=samples[current-1], t=q.frames[frame-1];
  const before=err(q,q.stop), after=err(q,q.guard), change=delta(q);
  el("query").value=String(current);
  el("bearing").textContent="朝向 "+q.heading+"°";
  el("zoom").textContent=overview?"局部放大":"全层视图";
  for(const b of document.querySelectorAll("nav button")) b.setAttribute("aria-pressed",+b.dataset.id===current);
  const fmt=p=>p.map(x=>x.toFixed(2)).join(", ");
  el("coord").textContent="参考位置 ("+fmt(q.xy)+") m　·　DAE ("+fmt(t.dae)+") m";
  const grid=el("frames");
  const domain=Math.max(2,...q.frames.flatMap(z=>[dist(q.xy,z.dae),dist(q.xy,z.knn)]));
  if (!grid.children.length) {
    grid.innerHTML='<div class="row head"><span>帧</span><span>用时 / s</span><span>AP 数</span><span class="dae">True-DAE</span><span class="knn">WKNN</span></div>';
    for(let n=1;n<=4;n++){
      const b=document.createElement("button");b.onclick=()=>{pause();frame=n;display()};grid.appendChild(b);
    }
  }
  q.frames.forEach((f,i)=>{
    const n=i+1, button=grid.children[n];
    button.className="row"+(n===frame?" active":"");button.setAttribute("aria-pressed",n===frame);
    button.innerHTML="<span>0"+n+"</span><span>"+(f.ms/1000).toFixed(3)+"</span><span>"+f.aps+"</span>";
    for(const k of ["dae","knn"]){
      const cell=document.createElement("span");cell.className="val "+k;
      cell.textContent=err(q,n,k).toFixed(3);
      const bar=document.createElement("i");bar.style.width=(100*err(q,n,k)/domain).toFixed(1)+"%";cell.appendChild(bar);button.appendChild(cell);
    }
  });
  const inc=frame===1?0:t.aps-q.frames[frame-2].aps;
  el("timing").textContent="0"+frame+" / 04　·　"+(t.ms/1000).toFixed(3)+" s　·　"+(frame===1?"初见 "+t.aps:"新增 "+inc)+" AP";
  const f1=q.frames[1];
  let text=frame===1?"第一帧只有一次观测，尚不能比较相邻位置的变化。":q.repeated?"前两帧仅相隔 "+f1.ms+" ms，信号逐项相同，稳定判据在第 2 帧触发。":"前两帧信号不同，防重条件已满足。";
  if(frame>1) {
    const d=err(q,frame-1)-err(q,frame);
    text+=Math.abs(d)<1e-6?"当前估计保持不变。":"相对上一帧，DAE 误差"+(d>0?"减少 ":"增加 ")+Math.abs(d).toFixed(3)+" m。";
  }
  el("explain").textContent=text;
  el("stop").innerHTML="<em>第 "+q.stop+" 帧</em>"+before.toFixed(3)+" m";
  el("guard").innerHTML="<em>第 "+q.guard+" 帧</em>"+after.toFixed(3)+" m";
  el("wait").textContent="额外等待 "+((q.frames[q.guard-1].ms-q.frames[q.stop-1].ms)/1000).toFixed(3)+" s";
  el("outcome").textContent=Math.abs(change)<1e-6?"两种规则同时输出":(change>0?"误差减少 ":"误差增加 ")+Math.abs(change).toFixed(3)+" m";
  el("outcome").className=Math.abs(change)<1e-6?"":change>0?"knn":"dae";
  drawMap();plotAll();
}

function pause(){clearInterval(timer);timer=null;el("play").textContent="从头播放";}
function choose(i){pause();current=(i+119)%120+1;frame=samples[current-1].guard;display()}
samples.forEach(s=>el("query").add(new Option(pad(s.id),s.id)));
el("query").onchange=e=>choose(+e.target.value);
el("prev").onclick=()=>choose(current-1);
el("next").onclick=()=>choose(current+1);
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>choose(+b.dataset.id));
el("play").onclick=()=>{
  if(timer){pause();return}
  frame=1;display();el("play").textContent="暂停";
  timer=setInterval(()=>{frame++;display();if(frame===4)pause()},950);
};
el("zoom").onclick=()=>{overview=!overview;display()};
el("diff").onclick=e=>{
  const rect=el("diff").getBoundingClientRect();
  choose(Math.max(1,Math.min(120,Math.floor((e.clientX-rect.left-45)*120/(rect.width-50))+1)));
};
window.addEventListener("resize",()=>{drawMap();plotAll()});
floor.onload=drawMap;floor.src="floor.png";display();
