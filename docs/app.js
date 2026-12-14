const $=id=>document.getElementById(id);
let input, ready=false, busy=false, last=null, generation=0, worker;
function note(s){$('status').textContent=s}
function enable(){
 $('run').disabled=!ready||!input||busy;
 $('run').textContent=busy?'检测中…':ready?'开始检测':'正在载入模型…';
 for(const id of ['choose','restore','model','method','threshold'])$(id).disabled=busy;
}
function render(id,pixels,boxes=[]){
 const el=$(id),w=el.width=pixels.width,h=el.height=pixels.height,ctx=el.getContext('2d');
 ctx.putImageData(pixels,0,0);
 const size=Math.max(13,Math.round(w*.041));
 ctx.font='bold '+size+'px sans-serif';ctx.lineWidth=Math.max(2,w/150);
 for(const {xywh:[x,y,bw,bh],score} of boxes){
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
  if(d.ready){ready=true;enable();if(input)detect();return}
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
function failed(){worker.terminate();ready=busy=false;enable();note('组件加载失败。请使用新版浏览器，确认网络可用并刷新重试。');$('run').disabled=false;$('run').textContent='重新加载'}
function detect(){
 if(!ready||!input||busy)return;
 last={detector:$('model').value,method:$('method').value,threshold:Number($('threshold').value)};
 busy=true;enable();$('export').hidden=true;note('正在本机对比两幅画面…');worker.postMessage({...last,pixels:input});
}
async function change(src,name){
 const n=++generation,img=new Image();
 try{
  img.src=src;await img.decode();if(n!==generation||busy)return;
  if(Math.min(img.width,img.height)<32)throw Error();
  const ratio=Math.min(1,960/Math.max(img.width,img.height)), c=document.createElement('canvas');
  c.width=Math.max(1,Math.round(img.width*ratio));c.height=Math.max(1,Math.round(img.height*ratio));
  if(Math.min(c.width,c.height)<24)throw Error();
  const g=c.getContext('2d');g.drawImage(img,0,0,c.width,c.height);input=g.getImageData(0,0,c.width,c.height);
  $('title').textContent=name;render('left',input);render('right',input);
  $('export').hidden=true;$('a').textContent=$('b').textContent='';$('treatment').textContent='等待检测';enable();
  if(ready)detect();
 }catch(e){note('图片无法解码或尺寸过小，请选择另一张 JPG 或 PNG 照片。')}
 finally{if(src.startsWith('blob:'))URL.revokeObjectURL(src)}
}
$('choose').onclick=()=>$('file').click();
$('file').onchange=()=>{
 const f=$('file').files[0];$('file').value='';if(!f)return;
 if(f.size>25*1024*1024||!['image/png','image/jpeg','image/webp','image/avif','image/heic','image/heif','image/bmp'].includes(f.type))return note('请选择 25 MB 以内的 JPG、PNG、WebP 或浏览器支持的照片。');
 change(URL.createObjectURL(f),'我的照片');
};
function settings(){
 const yu=$('model').value==='YuNet';
 Object.assign($('threshold'),yu?{min:'.05',max:'.95',step:'.05',value:'.9'}:{min:'1',max:'12',step:'1',value:'5'});
 $('th').textContent=yu?'分数阈值':'最少邻居数';
 $('tip').textContent=yu?'内置暗图在阈值 0.90 时漏检。试着调到 0.70，再次检测，观察左图的人脸框。':'邻居数越大，保留检测框的条件越严格。试着对比 Gamma 和 CLAHE。';
 changed();
}
function changed(){
 $('value').textContent=Number($('threshold').value).toFixed($('model').value==='YuNet'?2:0);
 if(ready&&!busy)note('已调整参数。点击“开始检测”更新当前画面。');
}
$('threshold').oninput=changed;$('method').onchange=changed;$('model').onchange=settings;
$('run').onclick=()=>{if(ready)detect();else location.reload()};
$('restore').onclick=()=>{$('model').value='YuNet';$('method').value='Gamma';settings();change('astronaut_dark.png','内置暗光样例')};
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
 const url=location.origin+location.pathname;
 try{if(navigator.share){await navigator.share({title:document.title,url});return}
 await navigator.clipboard.writeText(url);$('share').textContent='链接已复制';setTimeout(()=>$('share').textContent='分享网页',2200)}
 catch(e){if(e.name!=='AbortError')prompt('复制下方链接',url)}
};
init();change('astronaut_dark.png','内置暗光样例');
