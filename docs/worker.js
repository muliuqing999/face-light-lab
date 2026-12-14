/* All pixel data stays inside this worker and its parent page. */
importScripts("opencv.js");
const model="face_detection_yunet_2023mar.onnx", cascade="haarcascade_frontalface_default.xml";
let yn,haar,clahe;
async function init(c) {
  await Promise.all([model,cascade].map(async name=>{
    const r=await fetch(name);
    if(!r.ok)throw Error('模型下载失败');
    c.FS_createDataFile('/',name,new Uint8Array(await r.arrayBuffer()),true,false,false);
  }));
  yn=new c.FaceDetectorYN(model,"",new c.Size(320,320),.9,.3,5000);
  haar=new c.CascadeClassifier();
  if(!haar.load(cascade))throw Error("Haar 加载失败");
  clahe=new c.CLAHE(2,new c.Size(8,8));
  self.onmessage=({data})=>{
    try{run(c,data)}catch(e){console.error(e);self.postMessage({error:"检测失败，请换一张较小的照片重试。"})}
  };
  self.postMessage({ready:true});
}
self.cv.then(c=>{init(c).catch(e=>{console.error(e);self.postMessage({fatal:true})})});
function run(c,{pixels,method,detector,threshold}){
 const memory=[];
 const take=v=>{memory.push(v);return v};
 const mat=()=>take(new c.Mat());
 try{
  const src=take(c.matFromImageData(pixels)), bgr=mat(),enh=mat();
  c.cvtColor(src,bgr,c.COLOR_RGBA2BGR);
  if(method==="Gamma"){
    let lut=take(c.matFromArray(1,256,c.CV_8UC1,Array.from({length:256},(_,i)=>Math.round(255*Math.pow(i/255,.45)))));
    c.LUT(bgr,lut,enh);
  }else if(method==="原图"){bgr.copyTo(enh)}
  else{
    const lab=mat(),channels=take(new c.MatVector());
    c.cvtColor(bgr,lab,c.COLOR_BGR2Lab);c.split(lab,channels);
    const L=take(channels.get(0)),out=mat();
    if(method==="CLAHE")clahe.apply(L,out);
    else{
      const f=mat(),blur=mat();
      L.convertTo(f,c.CV_32F);
      c.GaussianBlur(f,blur,new c.Size(0,0),24,24,c.BORDER_DEFAULT);
      const l=f.data32F,b=blur.data32F,v=Float32Array.from(l,(x,j)=>Math.log1p(x)-Math.log1p(b[j]));
      const s=v.slice().sort(),lo=s[Math.floor((s.length-1)*.01)],hi=s[Math.floor((s.length-1)*.99)];
      L.copyTo(out);const dest=out.data;
      if(hi-lo>1e-6)for(let i=0;i<v.length;i++)dest[i]=Math.min(255,Math.max(0,Math.round((v[i]-lo)*255/(hi-lo))));
    }
    channels.set(0,out);c.merge(channels,lab);c.cvtColor(lab,enh,c.COLOR_Lab2BGR);
  }
  function detect(m){
    let hits=[];
    if(detector==="YuNet"){
      const found=mat();yn.setInputSize(new c.Size(m.cols,m.rows));yn.setScoreThreshold(threshold);yn.detect(m,found);
      for(let i=0;i<found.rows;i++){
        const row=found.data32F.subarray(i*15,i*15+15);
        hits.push({xywh:Array.from(row.slice(0,4)),score:row[14]});
      }
    }else{
      const gray=mat(),boxes=take(new c.RectVector());
      c.cvtColor(m,gray,c.COLOR_BGR2GRAY);
      haar.detectMultiScale(gray,boxes,1.1,threshold,0,new c.Size(24,24),new c.Size(0,0));
      for(let i=0;i<boxes.size();i++){const {x,y,width,height}=boxes.get(i);hits.push({xywh:[x,y,width,height],score:null})}
    }
    return hits;
  }
  const before=detect(bgr),after=method==='原图'?before:detect(enh),rgba=mat();
  c.cvtColor(enh,rgba,c.COLOR_BGR2RGBA);
  const data=new Uint8ClampedArray(rgba.data);
  self.postMessage({before,after,data},[data.buffer]);
 }finally{for(const item of memory.reverse())item.delete()}
}
