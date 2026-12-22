async (url,initial)=>{
const root=document.createElement('div')
document.body.appendChild(root)
root.innerHTML='<p>The first ten candidates start selected. Click a blue box to keep it. Click green to remove it. Drag around a missed word to add it. Green boxes will be exported.</p><canvas style="max-width:100%;touch-action:none;cursor:crosshair"></canvas><p></p><div></div><label>Clean mask? <select><option>Choose</option><option>Yes</option><option>No</option></select></label> <button>Save review</button> <button>Cancel</button>'
const c=root.querySelector('canvas'),ctx=c.getContext('2d'),msg=root.querySelectorAll('p')[1],tray=root.querySelector('div'),sel=root.querySelector('select')
const img=new Image();img.src=url;await img.decode()
c.width=img.width;c.height=img.height
let boxes=initial.map((b,i)=>({b,yes:i<10})),start=null
let hidden=false
const viewport=document.createElement('section')
viewport.style='overflow:auto;max-height:520px;border:1px solid #999'
c.before(viewport);viewport.append(c)
const bar=document.createElement('section')
viewport.before(bar)
bar.innerHTML='<label>Zoom <input type="range" min="100" max="350" value="100"></label> <button>Hide suggestions</button> <button>Clear selection</button>'
bar.querySelector('input').oninput=e=>{c.style.maxWidth="none";c.style.width=e.target.value+"%"}
function draw(temp){
 ctx.drawImage(img,0,0);ctx.lineWidth=3
 for(const {b:[x,y,r,d],yes} of boxes){if(hidden&&!yes)continue;ctx.strokeStyle=yes?'#008848':'#2074ee';ctx.strokeRect(x,y,r-x,d-y)}
 if(temp){ctx.strokeStyle='#f60';ctx.strokeRect(start[0],start[1],temp[0]-start[0],temp[1]-start[1]);return}
 tray.replaceChildren()
 for(const item of boxes.filter(i=>i.yes)){
 const [x,y,r,d]=item.b,v=document.createElement('canvas');v.width=r-x;v.height=d-y;v.style='height:52px;max-width:100%;margin:5px;border:1px solid #098';v.getContext('2d').drawImage(img,x,y,r-x,d-y,0,0,r-x,d-y);v.onclick=()=>{item.yes=false;draw()};tray.appendChild(v)}
 msg.textContent=tray.children.length+' / 10 kept. Click a preview to reject it.'
}
function point(e){const a=c.getBoundingClientRect();return [Math.round(Math.max(0,Math.min(1,(e.clientX-a.left)/a.width))*c.width),Math.round(Math.max(0,Math.min(1,(e.clientY-a.top)/a.height))*c.height)]}
c.onpointerdown=e=>{start=point(e);c.setPointerCapture(e.pointerId)}
c.onpointermove=e=>{if(start)draw(point(e))}
c.onpointerup=e=>{
 if(!start)return
 let [x,y]=start,[r,d]=point(e);start=null
 if(Math.abs(r-x)>6&&Math.abs(d-y)>6)boxes.push({b:[Math.min(x,r),Math.min(y,d),Math.max(x,r),Math.max(y,d)],yes:true})
 else{let hit=boxes.slice().reverse().find(({b,yes})=>(yes||!hidden)&&x>=b[0]&&x<=b[2]&&y>=b[1]&&y<=b[3]);if(hit)hit.yes=!hit.yes}
 draw()
}
draw()
return await new Promise(resolve=>{
const [toggle,clear,save,cancel]=root.querySelectorAll('button')
toggle.onclick=()=>{hidden=!hidden;toggle.textContent=hidden?'Show suggestions':'Hide suggestions';draw()}
clear.onclick=()=>{boxes=initial.map(b=>({b,yes:false}));draw()}
cancel.onclick=()=>{root.remove();resolve(null)}
save.onclick=()=>{
 const kept=boxes.filter(i=>i.yes).map(i=>i.b)
 if(kept.length!==10||sel.value==='Choose'){msg.textContent='Choose mask status and keep exactly 10 words.';return}
 for(let i=0;i<kept.length;i++)for(let j=0;j<i;j++){
 const [x,y,r,d]=kept[i],[a,b,u,v]=kept[j]
 if(Math.max(0,Math.min(r,u)-Math.max(x,a))*Math.max(0,Math.min(d,v)-Math.max(y,b))>.25*Math.min((r-x)*(d-y),(u-a)*(v-b))){msg.textContent='Overlapping selections. Remove one using the preview.';return}
}
 root.remove();resolve([kept,sel.value])
}
})
}
