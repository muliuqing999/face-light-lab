const $=id=>document.getElementById(id);
const scenes={
 backlight:{title:'逆光',model:'Haar',method:'CLAHE',threshold:5,observe:'背景亮、脸部暗。比较两侧的眉眼，看看局部增强后有没有出现人脸框。'},
 low:{title:'低照度',model:'Haar',method:'Gamma',threshold:5,observe:'整张照片都偏暗。观察伽马校正如何同时提亮脸部和衣服。'},
 glare:{title:'局部强光',model:'YuNet',method:'Retinex',threshold:.70,observe:'脸上部分区域已经过曝。看看增强后，原来的人脸框还能不能保留。'},
 uneven:{title:'光照不均',model:'YuNet',method:'Retinex',threshold:.70,observe:'左右脸亮度不同。比较阴影中的细节，再看两边的框和分数。'},
 dark:{title:'暗光阈值实验',model:'YuNet',method:'Gamma',threshold:.90,observe:'先看 0.90 的结果，再把分数阈值调到 0.70，点“开始检测”，观察左图。'}
};
const buttons=Array.from(document.querySelectorAll('[data-scene]'));
let input, ready=false, busy=false, loading=false, last=null, generation=0, worker, scene=null, failedInit=false;
function note(s){$('status').textContent=s}
function enable(){
 $('run').disabled=!failedInit&&(!ready||!input||busy||loading);
 $('run').textContent=failedInit?'重新加载':busy?'检测中…':loading?'正在载入样例…':ready?'开始检测':'正在载入模型…';
 for(const id of ['choose','restore','model','method','threshold','auto','legacy'])$(id).disabled=busy||loading;
 for(const btn of buttons)btn.disabled=busy||loading;
}
function render(id,pixels,boxes=[]){
 const el=$(id),w=el.width=pixels.width,h=el.height=pixels.height,ctx=el.getContext('2d');
 ctx.putImageData(pixels,0,0);
 const size=Math.max(13,Math.round(w*.041));
 ctx.font='bold '+size+'px sans-serif';ctx.lineWidth=Math.max(2,w/150);
 for(const {xywh:[x,y,bw,bh],score} of boxes){
  ctx.strokeStyle='#162e38';ctx.lineWidth=Math.max(4,w/85);ctx.strokeRect(x,y,bw,bh);
  ctx.lineWidth=Math.max(2,w/150);
  ctx.strokeStyle=ctx.fillStyle='#ffe538';ctx.strokeRect(x,y,bw,bh);
  if(score!=null){
   const s=score.toFixed(3),cw=ctx.measureText(s).width+8,tx=Math.max(0,Math.min(w-cw,x)),ty=Math.max(0,y-size-7);
   ctx.fillRect(tx,ty,cw,size+6);ctx.fillStyle='#182b31';ctx.fillText(s,tx+4,ty+size);
  }
 }
}
function init(){
 worker=new Worker('worker.js');
 worker.onerror=failed;
 worker.onmessage=({data:d})=>{
  if(d.fatal)return failed();
  if(d.ready){ready=true;enable();if(input&&!loading)detect();return}
  busy=false;enable();
  if(d.error)return note(d.error);
  const {width,height}=input;
  render('left',input,d.before);render('right',new ImageData(d.data,width,height),d.after);
  $('a').textContent=d.before.length+' 个框';$('b').textContent=d.after.length+' 个框';
  $('treatment').textContent=last.method==='原图'?'不增强':last.method+' 增强后';
  Object.assign(last,{width,height,before:d.before,after:d.after});
  $('export').hidden=false;
  note(last.detector+' · '+(last.detector==='YuNet'?'阈值 '+last.threshold.toFixed(2):'最少邻居数 '+last.threshold)+' · '+last.method+'　'+
   (d.after.length>d.before.length?'增强后多检出 '+(d.after.length-d.before.length)+' 个候选框，请核对位置。':d.after.length<d.before.length?'增强后候选框变少，请检查是否有漏检。':'两侧框数相同，可比较框的位置或调整参数。'));
 };
}
function failed(){worker.terminate();failedInit=true;ready=busy=false;enable();note('组件加载失败。请使用新版浏览器，确认网络可用并刷新重试。')}
function detect(){
 if(!ready||!input||busy||loading)return;
 last={scene:scene||'custom',detector:$('model').value,method:$('method').value,threshold:Number($('threshold').value)};
 busy=true;enable();$('export').hidden=true;note('正在本机对比两幅画面…');worker.postMessage({...last,pixels:input});
}
function sample(key,force=false){
 const src=key==='dark'?'astronaut_dark.png':key+'.png';
 return change(src,scenes[key].title+' · 模拟样例',key,force||$('auto').checked);
}
async function change(src,name,key=null,applyPreset=false){
 if(busy||loading)return;
 loading=true;enable();
 const n=++generation,img=new Image();
 try{
  img.src=src;await img.decode();if(n!==generation||busy)return;
  if(Math.min(img.width,img.height)<32)throw Error();
  const ratio=Math.min(1,960/Math.max(img.width,img.height)), c=document.createElement('canvas');
  c.width=Math.max(1,Math.round(img.width*ratio));c.height=Math.max(1,Math.round(img.height*ratio));
  if(Math.min(c.width,c.height)<24)throw Error();
  const g=c.getContext('2d');g.drawImage(img,0,0,c.width,c.height);input=g.getImageData(0,0,c.width,c.height);
  scene=key;
  if(applyPreset){
   const preset=scenes[key];
   $('model').value=preset.model;$('method').value=preset.method;
   settings(preset.threshold);
  }
  for(const btn of buttons)btn.setAttribute('aria-pressed',btn.dataset.scene===key);
  $('legacy').setAttribute('aria-pressed',key==='dark');
  $('observe').textContent=key?scenes[key].observe:'请核对黄色框是否落在人脸上。';
  $('title').textContent=name;render('left',input);render('right',input);
  loading=false;
  $('export').hidden=true;$('a').textContent=$('b').textContent='';$('treatment').textContent='等待检测';enable();
  if(ready)detect();
 }catch(e){note(key?'样例加载失败，请检查网络后重试。':'图片无法解码或尺寸过小，请选择另一张 JPG 或 PNG 照片。')}
 finally{loading=false;enable();if(src.startsWith('blob:'))URL.revokeObjectURL(src)}
}
$('choose').onclick=()=>$('file').click();
$('file').onchange=()=>{
 const f=$('file').files[0];$('file').value='';if(!f)return;
 if(f.size>25*1024*1024||!['image/png','image/jpeg','image/webp','image/avif','image/heic','image/heif','image/bmp'].includes(f.type))return note('请选择 25 MB 以内的 JPG、PNG、WebP 或浏览器支持的照片。');
 change(URL.createObjectURL(f),'我的照片');
};
function settings(value){
 const yu=$('model').value==='YuNet';
 Object.assign($('threshold'),yu?{min:'.05',max:'.95',step:'.05',value:value??.70}:{min:'1',max:'12',step:'1',value:value??5});
 $('th').textContent=yu?'分数阈值':'最少邻居数';
 $('tip').textContent=yu?'分数阈值越高，保留人脸框的条件越严格。':'最少邻居数越大，就需要更多位置相近的候选框，才能保留一个检测框。';
 changed();
}
function changed(){
 $('value').textContent=Number($('threshold').value).toFixed($('model').value==='YuNet'?2:0);
 if(ready&&!busy&&!loading){
  $('export').hidden=true;
  note('参数已调整。点击“开始检测”更新画面，当前仍显示上一次的结果。');
 }
}
$('threshold').oninput=changed;$('method').onchange=changed;$('model').onchange=()=>settings();
$('run').onclick=()=>{if(ready)detect();else location.reload()};
for(const btn of buttons)btn.onclick=()=>sample(btn.dataset.scene);
$('legacy').onclick=()=>sample('dark',true);
$('restore').onclick=()=>{$('auto').checked=true;sample('backlight',true)};
function save(blob,name){
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
$('save').onclick=()=>{
 const c=document.createElement('canvas'),w=last.width,h=last.height; c.width=2*w;c.height=h;
 const g=c.getContext('2d');g.drawImage($('left'),0,0);g.drawImage($('right'),w,0);
 c.toBlob(b=>save(b,'face-comparison.png'));
};
$('json').onclick=()=>save(new Blob([JSON.stringify(last,null,2)],{type:'application/json'}),'detections.json');
function tab(movie){
 $('images').setAttribute('aria-pressed',!movie);$('movies').setAttribute('aria-pressed',movie);
 $('experiment').hidden=movie;$('film').hidden=!movie;
 if(movie)$('video').play().catch(()=>{});else $('video').pause();
}
$('movies').onclick=()=>tab(true);$('images').onclick=()=>tab(false);
$('share').onclick=async()=>{
 const url=location.origin+location.pathname+(scene?'?scene='+scene:'');
 try{if(navigator.share){await navigator.share({title:document.title,url});return}
 await navigator.clipboard.writeText(url);$('share').textContent='链接已复制';setTimeout(()=>$('share').textContent='分享网页',2200)}
 catch(e){if(e.name!=='AbortError')prompt('复制下方链接',url)}
};
const startScene=new URLSearchParams(location.search).get('scene');
init();sample(Object.hasOwn(scenes,startScene)?startScene:'backlight',true);
