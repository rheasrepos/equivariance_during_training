function dec(d){const s=atob(d.b64);const a=new Float32Array(s.length);for(let i=0;i<s.length;i++){let v=s.charCodeAt(i);if(v>127)v-=256;a[i]=v/127*d.scale;}return a;}
function el(tag,attrs,parent){const ns="http://www.w3.org/2000/svg";const e=document.createElementNS(ns,tag);for(const k in attrs||{})e.setAttribute(k,attrs[k]);if(parent)parent.appendChild(e);return e;}
function clear(e){while(e.firstChild)e.removeChild(e.firstChild);}
function fmtk(s){return s>=1000?(s/1000).toFixed(s%1000?1:0)+"k":String(s);}
function lin(d0,d1,r0,r1){const k=(r1-r0)/(d1-d0);return v=>r0+(v-d0)*k;}
function player(slider,onTick){let t=null;const btn=document.getElementById("play");function stop(){if(t){clearInterval(t);t=null;btn.textContent="play";btn.classList.remove("on");}}
 btn.onclick=()=>{if(t){stop();return;}btn.textContent="pause";btn.classList.add("on");t=setInterval(()=>{let v=+slider.value+1;if(v>+slider.max){stop();return;}slider.value=v;onTick();},550);};return stop;}
function axes(svg,x0,x1,y0,y1,X,Y,opts){opts=opts||{};const g=el("g",{},svg);
 el("line",{x1:X(x0),x2:X(x1),y1:Y(y0),y2:Y(y0),stroke:"#8a8f9c"},g);el("line",{x1:X(x0),x2:X(x0),y1:Y(y0),y2:Y(y1),stroke:"#8a8f9c"},g);
 (opts.xt||[]).forEach(t=>{el("line",{x1:X(t),x2:X(t),y1:Y(y0),y2:Y(y0)+4,stroke:"#8a8f9c"},g);const tx=el("text",{x:X(t),y:Y(y0)+16,"font-size":"11","text-anchor":"middle",fill:"#6b7080"},g);tx.textContent=opts.xf?opts.xf(t):t;});
 (opts.yt||[]).forEach(t=>{el("line",{x1:X(x0)-4,x2:X(x0),y1:Y(t),y2:Y(t),stroke:"#8a8f9c"},g);const tx=el("text",{x:X(x0)-7,y:Y(t)+4,"font-size":"11","text-anchor":"end",fill:"#6b7080"},g);tx.textContent=opts.yf?opts.yf(t):t;});
 if(opts.xl){const tx=el("text",{x:(X(x0)+X(x1))/2,y:Y(y0)+32,"font-size":"12","text-anchor":"middle",fill:"#6b7080"},g);tx.textContent=opts.xl;}
 if(opts.yl){const tx=el("text",{x:X(x0)-40,y:(Y(y0)+Y(y1))/2,"font-size":"12","text-anchor":"middle",fill:"#6b7080",transform:`rotate(-90 ${X(x0)-40} ${(Y(y0)+Y(y1))/2})`},g);tx.textContent=opts.yl;}
 return g;}
// Dec 9: drag-to-rotate 3-D canvas (form from the SDL project's blog widgets). render(ctx,P,W,H); P(x,y,z) -> [sx,sy,depth]; box coordinates in [-0.5,0.5].
function view3d(box,render,opt){opt=opt||{};const cv=document.createElement('canvas');box.appendChild(cv);box.style.position='relative';box.style.touchAction='none';box.style.cursor='grab';
 const ctx=cv.getContext('2d');const st={yaw:opt.yaw??-0.6,pitch:opt.pitch??0.45};
 function draw(){const W=box.clientWidth||700,H=Math.round(Math.min(opt.maxH||520,W*(opt.aspect||0.68))),dpr=window.devicePixelRatio||1;cv.width=W*dpr;cv.height=H*dpr;cv.style.width=W+'px';cv.style.height=H+'px';ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#fff';ctx.fillRect(0,0,W,H);
  const P=(x,y,z)=>{const c=Math.cos(st.yaw),s=Math.sin(st.yaw);const x1=x*c-y*s,y1=x*s+y*c;const cp=Math.cos(st.pitch),sp=Math.sin(st.pitch);const y2=y1*cp-z*sp,z2=y1*sp+z*cp;const sc=Math.min(W,H)*(opt.zoom||0.8);return[W/2+x1*sc,H/2-z2*sc,y2]};
  render(ctx,P,W,H);ctx.strokeStyle='#333';ctx.lineWidth=2;ctx.strokeRect(1,1,W-2,H-2)}
 let drag=null;box.onpointerdown=e=>{drag=[e.clientX,e.clientY,st.yaw,st.pitch];box.setPointerCapture(e.pointerId);box.style.cursor='grabbing'};box.onpointerup=()=>{drag=null;box.style.cursor='grab'};
 box.onpointermove=e=>{if(!drag)return;st.yaw=drag[2]+(e.clientX-drag[0])*0.01;st.pitch=Math.min(1.5,Math.max(-1.5,drag[3]+(e.clientY-drag[1])*0.01));draw()};
 window.addEventListener('resize',draw);return{draw,st}}
function axes3d(ctx,P,labels){const L=[[[-.5,-.5,-.5],[.5,-.5,-.5]],[[-.5,-.5,-.5],[-.5,.5,-.5]],[[-.5,-.5,-.5],[-.5,-.5,.5]]];ctx.strokeStyle='#999';ctx.lineWidth=1;ctx.font='12px Archivo, Helvetica, sans-serif';ctx.fillStyle='#666';
 L.forEach((l,i)=>{const a=P(...l[0]),b=P(...l[1]);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();ctx.fillText(labels[i],b[0]+4,b[1])})}
const PAL=[[155,89,182],[52,152,219],[78,205,196],[76,175,63],[254,202,87],[255,140,66]];
function numcol(n,P){const t=n/(P-1)*(PAL.length-1),i=Math.min(PAL.length-2,t|0),u=t-i;return'rgb('+PAL[i].map((v,k)=>Math.round(v+(PAL[i+1][k]-v)*u)).join(',')+')'}
function bits(b64,n){const b=Uint8Array.from(atob(b64),c=>c.charCodeAt(0)),o=new Uint8Array(n);for(let i=0;i<n;i++)o[i]=(b[i>>3]>>(7-(i&7)))&1;return o}
function u8(b64){return Uint8Array.from(atob(b64),c=>c.charCodeAt(0))}
